use std::{env, fs, path::PathBuf};
fn main() {
    let mut output = String::new();
    for dir in ["commands", "routes"] {
        println!("cargo:rerun-if-changed={dir}");
        let mut names = fs::read_dir(dir)
            .unwrap()
            .map(|p| {
                fs::read_to_string(p.unwrap().path())
                    .unwrap()
                    .trim()
                    .to_owned()
            })
            .collect::<Vec<_>>();
        names.sort();
        output += &format!("pub const {}:&[&str]=&{:?};\n", dir.to_uppercase(), names);
    }
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("registry.rs"),
        output,
    )
    .unwrap();
}
