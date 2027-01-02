use super::Level;
use std::{
    ffi::c_void,
    fs::File,
    io,
    os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::Path,
    ptr::null_mut,
};
use windows_sys::Win32::{
    Foundation::*,
    Security::{Authorization::*, *},
    Storage::FileSystem::*,
    System::{Memory::*, ProcessStatus::*, SystemInformation::*, Threading::*},
};

fn status() -> Option<MEMORYSTATUSEX> {
    let mut info = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: the structure includes the exact required buffer length.
    (unsafe { GlobalMemoryStatusEx(&mut info) } != 0).then_some(info)
}
pub fn total() -> Option<u64> {
    let m = status()?;
    Some(m.ullTotalPhys.min(m.ullTotalPageFile))
}
pub fn available() -> Option<u64> {
    let m = status()?;
    Some(m.ullAvailPhys.min(m.ullAvailPageFile))
}
pub fn footprint(pid: u32) -> Option<u64> {
    // SAFETY: own and close the handle returned by Windows.
    let process = unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, 0, pid);
        if handle.is_null() {
            return None;
        }
        OwnedHandle::from_raw_handle(handle)
    };
    let mut info = PROCESS_MEMORY_COUNTERS_EX {
        cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: the extended structure has the same prefix as the base counters.
    (unsafe {
        K32GetProcessMemoryInfo(
            process.as_raw_handle(),
            std::ptr::from_mut(&mut info).cast(),
            info.cb,
        )
    } != 0)
        .then_some(info.PrivateUsage as u64)
}
/// End a process. One that is already gone is fine.
pub fn end(pid: u32) -> io::Result<()> {
    // SAFETY: own and close the handle returned by Windows.
    unsafe {
        let handle = OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            let error = io::Error::last_os_error();
            // ERROR_INVALID_PARAMETER: no process has this number.
            return if error.raw_os_error() == Some(87) {
                Ok(())
            } else {
                Err(error)
            };
        }
        let handle = OwnedHandle::from_raw_handle(handle);
        if TerminateProcess(handle.as_raw_handle(), 1) == 0
            && WaitForSingleObject(handle.as_raw_handle(), 0) != 0
        {
            return Err(io::Error::last_os_error());
        }
        WaitForSingleObject(handle.as_raw_handle(), 5000);
    }
    Ok(())
}
pub fn pressure() -> Option<Level> {
    fn active(kind: MEMORY_RESOURCE_NOTIFICATION_TYPE) -> Option<bool> {
        // SAFETY: own and close the handle returned by Windows.
        unsafe {
            let handle = CreateMemoryResourceNotification(kind);
            if handle.is_null() {
                return None;
            }
            let handle = OwnedHandle::from_raw_handle(handle);
            let mut signaled = 0;
            (QueryMemoryResourceNotification(handle.as_raw_handle(), &mut signaled) != 0)
                .then_some(signaled != 0)
        }
    }
    Some(if active(LowMemoryResourceNotification)? {
        Level::Critical
    } else if active(HighMemoryResourceNotification)? {
        Level::Normal
    } else {
        Level::Warning
    })
}
struct Local(*mut c_void);
impl Drop for Local {
    fn drop(&mut self) {
        // SAFETY: all Local values own buffers allocated by the Windows security APIs.
        unsafe {
            LocalFree(self.0);
        }
    }
}
fn check(ok: i32) -> io::Result<()> {
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
fn descriptor() -> io::Result<Local> {
    // SAFETY: the token user structure and SID remain in an aligned buffer until converted.
    unsafe {
        let mut token = null_mut();
        check(OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_QUERY,
            &mut token,
        ))?;
        let token = OwnedHandle::from_raw_handle(token);
        let mut buffer = [0usize; 128];
        let mut len = 0;
        check(GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast(),
            size_of_val(&buffer) as u32,
            &mut len,
        ))?;
        let user = &*buffer.as_ptr().cast::<TOKEN_USER>();
        let mut sid = null_mut();
        check(ConvertSidToStringSidW(user.User.Sid, &mut sid))?;
        let _sid = Local(sid.cast());
        let mut n = 0;
        while *sid.add(n) != 0 {
            n += 1
        }
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(sid, n));
        let sddl: Vec<u16> = format!("O:{name}D:P(A;;FA;;;{name})\0")
            .encode_utf16()
            .collect();
        let mut desc = null_mut();
        check(ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            1,
            &mut desc,
            null_mut(),
        ))?;
        Ok(Local(desc))
    }
}
const INFO: u32 = OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION;
fn encoded(desc: &Local) -> io::Result<Vec<u16>> {
    let mut s = null_mut();
    let mut n = 0;
    // SAFETY: the API returns n wide characters, copied before releasing its allocation.
    unsafe {
        check(ConvertSecurityDescriptorToStringSecurityDescriptorW(
            desc.0, 1, INFO, &mut s, &mut n,
        ))?;
        let _s = Local(s.cast());
        Ok(std::slice::from_raw_parts(s, n as usize).to_vec())
    }
}
pub fn private(path: &Path, mode: &str) -> io::Result<File> {
    let mut name: Vec<u16> = path.as_os_str().encode_wide().collect();
    if name.contains(&0) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    name.push(0);
    let expected = descriptor()?;
    let attrs = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: expected.0,
        bInheritHandle: 0,
    };
    let (creation, access) = match mode {
        "read" => (OPEN_EXISTING, GENERIC_READ),
        "lock" => (OPEN_ALWAYS, GENERIC_READ | GENERIC_WRITE),
        _ => (CREATE_NEW, GENERIC_READ | GENERIC_WRITE),
    };
    // SAFETY: create with a protected ACL in one operation. Verify owner and DACL
    // on the opened handle, refusing even an existing lock with wider permissions.
    unsafe {
        let h = CreateFileW(
            name.as_ptr(),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            &attrs,
            creation,
            FILE_FLAG_OPEN_REPARSE_POINT,
            null_mut(),
        );
        if h == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let file = File::from_raw_handle(h);
        let mut meta = BY_HANDLE_FILE_INFORMATION::default();
        check(GetFileInformationByHandle(h, &mut meta))?;
        if meta.nNumberOfLinks != 1
            || meta.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)
                != 0
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut actual = null_mut();
        let code = GetSecurityInfo(
            h,
            SE_FILE_OBJECT,
            INFO,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            &mut actual,
        );
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code as i32));
        }
        if encoded(&Local(actual))? != encoded(&expected)? {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(file)
    }
}
#[test]
fn windows_native() {
    assert!(available().unwrap() <= total().unwrap());
    assert!(footprint(std::process::id()).unwrap() > 0);
    assert!(pressure().is_some());
    let path = std::env::temp_dir().join(format!("engine-private-{}", std::process::id()));
    drop(private(&path, "new").unwrap());
    drop(private(&path, "read").unwrap());
    std::fs::remove_file(path).unwrap();
}
