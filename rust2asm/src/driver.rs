//! Multi-file crate driver for rust2asm (M2 second step, muse 32581 /
//! 32603).
//!
//! An entry's extension chooses the static module layout. A Rust `.rs`
//! entry looks for `foo.rs` or `foo/mod.rs`; a legacy entry looks for
//! `foo.rsa` or `foo/mod.rsa` with the existing flat-file precedence.
//! Inline `mod foo { ... }` needs no file, but in Rust layout its
//! file-backed children live in the `foo/` directory. The driver also reads the
//! entry crate's `Cargo.toml` (searched upward from the entry file)
//! for path dependencies: each `name = { path = "..." }` entry must
//! point at a directory holding an `sa.mod` whose `package "..."`
//! declaration registers that name as an import root, so
//! `use <pkg>::<module>` lowers to a workspace-internal
//! `@import "<pkg>/<module>.sla"` (SLA workspace-package resolution,
//! `sla-parser/src/imports.rs`: `<package>/<rel>` against the
//! workspace member whose `sa.mod` declares that package).
//!
//! Registry dependencies (`name = "1.2.3"`) are loudly rejected (muse
//! 32581: `[dependencies]` naming anything beyond the house standard
//! surface is out of the subset). Only `.sla` module files are
//! imported from packages in v1 (`.sai` / `.sa` land later); the
//! driver scans each referenced `.sla` file for top-level `fn` names
//! so `pkg::mod::item` paths resolve to bare SLA names — the SLA side
//! has no module namespacing or visibility, so every scanned `fn` is
//! usable and the SLA compiler is the backstop for a missing symbol.

use crate::ast::Item;
use crate::error::{RsaError, RsaResult};
use crate::parser::parse_source;
use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

enum ModuleLayout {
    Legacy,
    Rust { root: PathBuf },
}

/// One loaded module: its path in the crate (`[]` is the crate root)
/// plus the parsed items and the file it came from.
#[derive(Debug, Clone)]
pub struct LoadedModule {
    pub path: Vec<String>,
    pub items: Vec<Item>,
    pub file_path: PathBuf,
    /// Directory of the declaring file: nested `mod bar;` resolves
    /// against it (see `module_file_candidates`).
    pub dir: PathBuf,
}

/// An SLA package registered as an import root: the `sa.mod` package
/// name and the directory that holds the package.
#[derive(Debug, Clone)]
pub struct Package {
    pub name: String,
    pub root: PathBuf,
}

/// A `fn` declaration scanned from a package `.sla` file: its name
/// plus its parameter types, translated to rust2asm (.rsa) spellings
/// at scan time (SLA `Str` -> `String`, SLA `&Str` -> `&str`; an SLA
/// raw-`String` parameter has no .rsa spelling that wants a view, so
/// it becomes the `__sla_raw_string` sentinel, which no str check
/// accepts). `params` is None when the declaration line cannot be
/// parsed (e.g. a multi-line signature): the fn is still known by
/// name, but its call sites are not coerced (S05 behaviour).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlaFnSig {
    pub name: String,
    pub params: Option<Vec<String>>,
}

/// A whole crate: every loaded module plus the registered packages
/// and the `.sla` symbols scanned for package-module references.
#[derive(Debug, Clone, Default)]
pub struct Crate {
    pub modules: Vec<LoadedModule>,
    pub packages: Vec<Package>,
    /// (package, module path segments) -> `fn` declarations scanned
    /// from the top of that package's `<mod>.sla` file (names plus
    /// parameter types, translated to .rsa spellings).
    pub pkg_symbols: HashMap<(String, Vec<String>), Vec<SlaFnSig>>,
}

/// Lower an entry source file (plus its module tree and Cargo.toml)
/// to `.sla` source text.
pub fn emit_sla_file(entry: &Path) -> RsaResult<String> {
    let krate = load_crate(entry)?;
    crate::lower::emit_sla_crate(&krate)
}

/// Load a crate: parse the entry file, recursively load `mod foo;`
/// files, then resolve the Cargo.toml path dependencies and scan the
/// `.sla` files referenced by package `use` items.
pub fn load_crate(entry: &Path) -> RsaResult<Crate> {
    let rust_layout = entry.extension().is_some_and(|ext| ext == "rs");
    if rust_layout {
        let meta = std::fs::symlink_metadata(entry).map_err(|e| {
            RsaError::lower(format!("cannot read entry file {}: {e}", entry.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(RsaError::lower(format!(
                "Rust source entry {} must be a regular file, not a symlink",
                entry.display()
            )));
        }
    }
    let entry = normalize(entry)?;
    let dir = entry.parent().unwrap_or(Path::new(".")).to_path_buf();
    let layout = if rust_layout {
        ModuleLayout::Rust { root: dir.clone() }
    } else {
        ModuleLayout::Legacy
    };
    let src = std::fs::read_to_string(&entry).map_err(|e| {
        RsaError::lower(format!(
            "cannot read entry file {}: {e}",
            entry.display()
        ))
    })?;
    let file = parse_source(&src)?;
    let mut krate = Crate::default();
    let mut loaded: HashMap<PathBuf, Vec<String>> = HashMap::new();
    loaded.insert(entry.clone(), Vec::new());
    load_module(
        &mut krate,
        &mut loaded,
        &layout,
        Vec::new(),
        file.items,
        entry.clone(),
        dir,
    )?;
    krate.packages = load_packages(&entry)?;
    scan_package_uses(&mut krate)?;
    Ok(krate)
}

/// Recursively register a module's items; `mod foo;` loads a file,
/// inline `mod foo { ... }` recurses in place (same file, so the
/// file guard below does not apply to it).
fn load_module(
    krate: &mut Crate,
    loaded: &mut HashMap<PathBuf, Vec<String>>,
    layout: &ModuleLayout,
    path: Vec<String>,
    items: Vec<Item>,
    file_path: PathBuf,
    dir: PathBuf,
) -> RsaResult<()> {
    krate.modules.push(LoadedModule {
        path: path.clone(),
        items: items.clone(),
        file_path: file_path.clone(),
        dir: dir.clone(),
    });
    for item in &items {
        match item {
            Item::Mod {
                name,
                inline: None,
                ..
            } => {
                let child_file = resolve_module_file(name, &path, &dir, layout)?;
                let mut child_path = path.clone();
                child_path.push(name.clone());
                load_file_module(krate, loaded, layout, child_path, child_file)?;
            }
            Item::Mod {
                name,
                inline: Some(inner),
                ..
            } => {
                let mut child_path = path.clone();
                child_path.push(name.clone());
                load_module(
                    krate,
                    loaded,
                    layout,
                    child_path,
                    inner.clone(),
                    file_path.clone(),
                    match layout {
                        ModuleLayout::Legacy => dir.clone(),
                        ModuleLayout::Rust { .. } => dir.join(name),
                    },
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Load a whole file as a module, guarded so one file is never loaded
/// as two different modules.
fn load_file_module(
    krate: &mut Crate,
    loaded: &mut HashMap<PathBuf, Vec<String>>,
    layout: &ModuleLayout,
    path: Vec<String>,
    file: PathBuf,
) -> RsaResult<()> {
    if let Some(prev) = loaded.get(&file) {
        if *prev != path {
            return Err(RsaError::lower(format!(
                "file {} is loaded as both module '{}' and module '{}'",
                file.display(),
                prev.join("::"),
                path.join("::")
            )));
        }
        return Ok(());
    }
    loaded.insert(file.clone(), path.clone());
    let src = std::fs::read_to_string(&file).map_err(|e| {
        RsaError::lower(format!(
            "cannot read module file {} for 'mod {};': {e}",
            file.display(),
            path.join("::")
        ))
    })?;
    let parsed = parse_source(&src)?;
    let dir = module_base_dir(&file, layout);
    load_module(krate, loaded, layout, path, parsed.items, file, dir)
}

/// Directory for a loaded child's own static modules. Rust treats a
/// child `foo.rs` as `<dir>/foo`, including `lib.rs` or `main.rs`
/// used as child names. A child `foo/mod.rs` already lives there.
fn module_base_dir(file: &Path, layout: &ModuleLayout) -> PathBuf {
    let dir = file.parent().unwrap_or(Path::new(".")).to_path_buf();
    let stem = file
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if stem == "mod"
        || (matches!(layout, ModuleLayout::Legacy) && matches!(stem.as_str(), "main" | "lib"))
    {
        dir
    } else {
        dir.join(stem)
    }
}

fn module_file_candidates(name: &str, dir: &Path, extension: &str) -> [PathBuf; 2] {
    [
        dir.join(format!("{name}.{extension}")),
        dir.join(name).join(format!("mod.{extension}")),
    ]
}

fn resolve_module_file(
    name: &str,
    parent: &[String],
    dir: &Path,
    layout: &ModuleLayout,
) -> RsaResult<PathBuf> {
    let mut path = parent.to_vec();
    path.push(name.to_string());
    let extension = match layout {
        ModuleLayout::Legacy => "rsa",
        ModuleLayout::Rust { .. } => "rs",
    };
    let [flat, nested] = module_file_candidates(name, dir, extension);
    match layout {
        ModuleLayout::Legacy => {
            if flat.is_file() {
                return Ok(flat);
            }
            if nested.is_file() {
                return Ok(nested);
            }
        }
        ModuleLayout::Rust { root } => match (
            rust_module_candidate(root, &flat)?,
            rust_module_candidate(root, &nested)?,
        ) {
            (Some(_), Some(_)) => return Err(RsaError::lower(format!(
                "file for module '{}' found at both {} and {} (rustc E0761)",
                path.join("::"),
                flat.display(),
                nested.display(),
            ))),
            (Some(file), None) | (None, Some(file)) => return Ok(file),
            (None, None) => {}
        },
    }
    let code = if extension == "rs" { " (rustc E0583)" } else { "" };
    Err(RsaError::lower(format!(
        "module '{}' not found: 'mod {name};' looked for {} (and {}), none exists{code}",
        path.join("::"),
        flat.display(),
        nested.display(),
    )))
}

/// Inspect each component below the caller's resolved entry directory
/// without following module symlinks. Only ordinary in-tree source
/// files are handed to the existing module reader.
fn rust_module_candidate(root: &Path, candidate: &Path) -> RsaResult<Option<PathBuf>> {
    let outside = || {
        RsaError::lower(format!(
            "Rust module candidate {} is outside the entry directory",
            candidate.display()
        ))
    };
    let relative = candidate.strip_prefix(root).map_err(|_| outside())?;
    let mut components = relative.components().peekable();
    let mut checked = root.to_path_buf();
    while let Some(component) = components.next() {
        let Component::Normal(name) = component else {
            return Err(outside());
        };
        checked.push(name);
        let meta = match std::fs::symlink_metadata(&checked) {
            Ok(meta) => meta,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(RsaError::lower(format!(
                "cannot inspect Rust module candidate {}: {e}", checked.display()
            ))),
        };
        if meta.file_type().is_symlink() {
            return Err(RsaError::lower(format!(
                "symbolic links are not supported in Rust module paths: {}", checked.display()
            )));
        }
        let valid_kind = if components.peek().is_some() {
            meta.is_dir()
        } else {
            meta.is_file()
        };
        if !valid_kind {
            return Ok(None);
        }
    }
    let canonical = normalize(&checked)?;
    if !canonical.starts_with(root) {
        return Err(outside());
    }
    Ok(Some(canonical))
}

fn normalize(p: &Path) -> RsaResult<PathBuf> {
    std::fs::canonicalize(p).map_err(|e| {
        RsaError::lower(format!("cannot resolve path {}: {e}", p.display()))
    })
}

/// Find the entry crate's `Cargo.toml` by walking up from the entry
/// file's directory (at most 5 levels), then read its path
/// dependencies into package roots. No `Cargo.toml` found means no
/// package imports (single-file samples take this path).
fn load_packages(entry: &Path) -> RsaResult<Vec<Package>> {
    let mut dir = entry
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let mut manifest: Option<PathBuf> = None;
    for _ in 0..5 {
        let cand = dir.join("Cargo.toml");
        if cand.is_file() {
            manifest = Some(cand);
            break;
        }
        if !dir.pop() {
            break;
        }
    }
    let Some(manifest) = manifest else {
        return Ok(Vec::new());
    };
    let text = std::fs::read_to_string(&manifest).map_err(|e| {
        RsaError::lower(format!("cannot read {}: {e}", manifest.display()))
    })?;
    let manifest_dir = manifest.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut packages = Vec::new();
    for (dep_name, dep_path) in parse_path_deps(&text, &manifest)? {
        let dep_dir = normalize(&manifest_dir.join(&dep_path))?;
        let package_name = read_sa_mod_package(&dep_dir)?;
        if package_name != dep_name {
            // The Cargo dependency name and the sa.mod package name
            // need not match (Cargo renames are legal); the import
            // root is the sa.mod package name, which is what SLA
            // resolves. Keep both visible in the error surface by
            // recording the sa.mod name.
            let _ = dep_name;
        }
        packages.push(Package {
            name: package_name,
            root: dep_dir,
        });
    }
    Ok(packages)
}

/// Minimal `Cargo.toml` reader: only what the driver needs — the
/// `[dependencies]` table's `path = "..."` entries. Any other
/// dependency form (a version string, a git URL, ...) is a loud
/// rejection: only workspace-local path dependencies exist in v1.
fn parse_path_deps(text: &str, manifest: &Path) -> RsaResult<Vec<(String, String)>> {
    let mut deps = Vec::new();
    let mut section = String::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if section != "dependencies" {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().to_string();
        let value = value.trim();
        if let Some(rest) = value.strip_prefix('{') {
            // Inline table: `{ path = "...", ... }`.
            let inner = rest.trim_end_matches('}');
            let mut path: Option<String> = None;
            for part in inner.split(',') {
                let Some((k, v)) = part.split_once('=') else {
                    continue;
                };
                if k.trim() == "path" {
                    path = Some(unquote(v.trim(), manifest, lineno + 1)?);
                }
            }
            match path {
                Some(p) => deps.push((key, p)),
                None => {
                    return Err(RsaError::lower(format!(
                        "{}:{}: dependency '{key}' has no 'path': only path dependencies are supported in rust2asm v1 (registry/git dependencies are rejected)",
                        manifest.display(),
                        lineno + 1
                    )));
                }
            }
        } else if value.starts_with('"') {
            return Err(RsaError::lower(format!(
                "{}:{}: dependency '{key}' is a registry version ('{value}'): only path dependencies are supported in rust2asm v1",
                manifest.display(),
                lineno + 1
            )));
        } else {
            return Err(RsaError::lower(format!(
                "{}:{}: dependency '{key}' has an unsupported form ('{value}'): only 'name = {{ path = \"...\" }}' is supported in rust2asm v1",
                manifest.display(),
                lineno + 1
            )));
        }
    }
    Ok(deps)
}

fn unquote(s: &str, manifest: &Path, lineno: usize) -> RsaResult<String> {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        Ok(s[1..s.len() - 1].to_string())
    } else {
        Err(RsaError::lower(format!(
            "{}:{lineno}: expected a quoted string, found '{s}'",
            manifest.display()
        )))
    }
}

/// Read the `package "..."` declaration from a package's `sa.mod`.
/// The file must exist and declare exactly one package name.
fn read_sa_mod_package(dir: &Path) -> RsaResult<String> {
    let sa_mod = dir.join("sa.mod");
    let text = std::fs::read_to_string(&sa_mod).map_err(|e| {
        RsaError::lower(format!(
            "path dependency at {} has no readable sa.mod: {e} (an SLA package needs 'package \"...\"' in sa.mod)",
            dir.display()
        ))
    })?;
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("package") {
            let rest = rest.trim();
            if let Some(name) = rest
                .strip_prefix('"')
                .and_then(|r| r.strip_suffix('"'))
            {
                if !name.is_empty() {
                    return Ok(name.to_string());
                }
            }
            return Err(RsaError::lower(format!(
                "sa.mod at {} has a malformed package declaration: '{line}'",
                sa_mod.display()
            )));
        }
    }
    Err(RsaError::lower(format!(
        "sa.mod at {} declares no package name (expected 'package \"...\"')",
        sa_mod.display()
    )))
}

/// For every package `use` across the crate, resolve the referenced
/// `.sla` module file under the package root and scan its top-level
/// `fn` declarations (names + parameter types) into `pkg_symbols`.
/// A missing module file or an unknown package is loud here, at load
/// time — not a silent skip that only surfaces as an SLA build error.
fn scan_package_uses(krate: &mut Crate) -> RsaResult<()> {
    let mut wanted: Vec<(String, Vec<String>)> = Vec::new();
    for m in &krate.modules {
        for item in &m.items {
            if let Item::Use { path, .. } = item {
                let segs: Vec<&str> = path.split("::").collect();
                if segs.is_empty() {
                    continue;
                }
                if !krate.packages.iter().any(|p| p.name == segs[0]) {
                    continue;
                }
                // `use pkg::a::b;` may mean module `a::b` or module
                // `a` + item `b`; both readings need the module file
                // scanned, so collect the longest module reading
                // (all segments after the package) and let lowering
                // disambiguate item vs module.
                if segs.len() > 1 {
                    wanted.push((
                        segs[0].to_string(),
                        segs[1..].iter().map(|s| s.to_string()).collect(),
                    ));
                }
            }
        }
    }
    wanted.sort();
    wanted.dedup();
    for (pkg, segs) in wanted {
        let root = krate
            .packages
            .iter()
            .find(|p| p.name == pkg)
            .expect("package checked above")
            .root
            .clone();
        // Longest reading first: `pkg::a::b` as module a/b, else as
        // module a + item b. The module file must exist either way.
        let mut scanned: Option<(Vec<String>, Vec<SlaFnSig>)> = None;
        for take in (1..=segs.len()).rev() {
            let mod_segs = &segs[..take];
            let mut rel = PathBuf::new();
            for s in mod_segs {
                rel.push(s);
            }
            rel.set_extension("sla");
            let file = root.join(&rel);
            if file.is_file() {
                let text = std::fs::read_to_string(&file).map_err(|e| {
                    RsaError::lower(format!("cannot read {}: {e}", file.display()))
                })?;
                scanned = Some((mod_segs.to_vec(), scan_sla_fns(&text)));
                break;
            }
        }
        let Some((mod_segs, fns)) = scanned else {
            return Err(RsaError::lower(format!(
                "package '{pkg}' has no module '{}': looked for '{}.sla' under {}",
                segs.join("::"),
                segs.join("/"),
                root.display()
            )));
        };
        krate.pkg_symbols.insert((pkg, mod_segs), fns);
    }
    Ok(())
}

/// Top-level `fn name(params)` declarations in an `.sla` file, with
/// their parameter types translated to .rsa spellings (see
/// `translate_sla_ty`). Only the declaration line shape is matched
/// (`fn` at line start, allowing leading whitespace); bodies are not
/// parsed. A declaration whose parameter list does not close on its
/// line (multi-line signature) still yields its name, with
/// `params: None`.
fn scan_sla_fns(text: &str) -> Vec<SlaFnSig> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim_start();
        let Some(rest) = line.strip_prefix("fn ") else {
            continue;
        };
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            continue;
        }
        let after = rest[name.len()..].trim_start();
        if !after.starts_with('(') {
            continue;
        }
        let params = scan_sla_params(after);
        out.push(SlaFnSig { name, params });
    }
    out
}

/// Parameter types of one `.sla` fn declaration, from the opening
/// paren onward, translated to .rsa spellings. None when the list
/// does not close on this line or a parameter has no `name: Type`
/// shape.
fn scan_sla_params(after: &str) -> Option<Vec<String>> {
    let mut depth = 0usize;
    let mut end = None;
    for (i, ch) in after.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &after[1..end?];
    if inner.trim().is_empty() {
        return Some(Vec::new());
    }
    let mut params = Vec::new();
    for p in split_top_level_commas(inner) {
        let (_, ty) = p.split_once(':')?;
        params.push(translate_sla_ty(ty.trim()));
    }
    Some(params)
}

/// Split on top-level commas (commas inside `<...>` do not split).
fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '<' => {
                depth += 1;
                cur.push(ch);
            }
            '>' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

/// Split `Base<Arg, ...>` into (base, args) on top-level commas;
/// None for a non-generic type.
fn split_sla_generic(norm: &str) -> Option<(String, Vec<String>)> {
    let lt = norm.find('<')?;
    if !norm.ends_with('>') {
        return None;
    }
    let base = norm[..lt].to_string();
    let inner = &norm[lt + 1..norm.len() - 1];
    Some((base, split_top_level_commas(inner)))
}

/// Translate one SLA type spelling to the .rsa spelling the
/// frontend's str checks understand: `Str` -> `String`, `&Str` ->
/// `&str`; SLA raw `String` (a parameter that takes a raw String, no
/// view) -> the `__sla_raw_string` sentinel, which no str check
/// accepts (probed 2026-12-06: SLA accepts `String` params and a raw
/// `format!` result passes directly, so it must never be coerced).
/// Generics translate recursively (`Result<Str, i32>` ->
/// `Result<String, i32>`); anything else passes through verbatim.
fn translate_sla_ty(ty: &str) -> String {
    let norm: String = ty.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some((base, args)) = split_sla_generic(&norm) {
        let inner: Vec<String> = args.iter().map(|a| translate_sla_ty(a)).collect();
        return format!("{base}<{}>", inner.join(", "));
    }
    match norm.as_str() {
        "Str" => "String".to_string(),
        "&Str" => "&str".to_string(),
        "String" | "&String" => "__sla_raw_string".to_string(),
        _ => norm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(path: &Path, content: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
    }

    fn tmp_crate(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rust2asm_driver_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_file_module_tree() {
        let dir = tmp_crate("tree");
        write_file(
            &dir.join("main.rsa"),
            "mod helper;\nmod inner { pub fn x() -> i32 { return 1; } }\nfn main() -> i32 { return helper::double(21); }\n",
        );
        write_file(
            &dir.join("helper.rsa"),
            "pub fn double(n: i32) -> i32 { return n * 2; }\n",
        );
        let krate = load_crate(&dir.join("main.rsa")).unwrap();
        assert_eq!(krate.modules.len(), 3);
        assert_eq!(krate.modules[0].path, Vec::<String>::new());
        assert_eq!(krate.modules[1].path, vec!["helper".to_string()]);
        assert_eq!(krate.modules[2].path, vec!["inner".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_missing_module_file() {
        let dir = tmp_crate("missing");
        write_file(&dir.join("main.rsa"), "mod nope;\nfn main() {}\n");
        let e = load_crate(&dir.join("main.rsa")).unwrap_err();
        assert!(e.to_string().contains("module 'nope' not found"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rust_directory_ambiguity_is_not_legacy_flat_precedence() {
        let dir = tmp_crate("rs-ambiguity");
        write_file(&dir.join("main.rs"), "mod child; fn main() {}");
        write_file(&dir.join("child.rs"), "pub fn flat() {}");
        write_file(&dir.join("child/mod.rs"), "pub fn nested() {}");
        let err = load_crate(&dir.join("main.rs")).unwrap_err().to_string();
        assert!(err.contains("E0761") && err.replace('\\', "/").contains("child/mod.rs"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rust_module_layout_refuses_in_tree_links() {
        use std::os::unix::fs::symlink;

        let dir = tmp_crate("rs-in-tree-link");
        write_file(&dir.join("main.rs"), "mod child; fn main() {}");
        symlink("main.rs", dir.join("entry_alias.rs")).unwrap();
        let err = load_crate(&dir.join("entry_alias.rs")).unwrap_err().to_string();
        assert!(err.contains("regular file, not a symlink"), "{err}");

        write_file(&dir.join("regular.rs"), "pub fn show() {}");
        let flat = dir.join("child.rs");
        symlink("regular.rs", &flat).unwrap();
        let err = load_crate(&dir.join("main.rs")).unwrap_err().to_string();
        assert!(err.contains("symbolic links are not supported"), "{err}");
        std::fs::remove_file(flat).unwrap();

        write_file(&dir.join("regular/mod.rs"), "pub fn show() {}");
        symlink("regular", dir.join("child")).unwrap();
        let err = load_crate(&dir.join("main.rs")).unwrap_err().to_string();
        assert!(err.contains("symbolic links are not supported"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_package_roots_from_cargo_toml() {
        let dir = tmp_crate("pkg");
        write_file(
            &dir.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\n\n[dependencies]\ngreet = { path = \"../greet\" }\n",
        );
        write_file(&dir.join("greet/sa.mod"), "package \"greet\"\n");
        write_file(
            &dir.join("greet/hello.sla"),
            "fn greet_answer() -> i32 {\n    return 42;\n}\n",
        );
        write_file(
            &dir.join("app/src/main.rsa"),
            "use greet::hello::greet_answer;\nfn main() -> i32 { return greet_answer(); }\n",
        );
        let krate = load_crate(&dir.join("app/src/main.rsa")).unwrap();
        assert_eq!(krate.packages.len(), 1);
        assert_eq!(krate.packages[0].name, "greet");
        assert_eq!(
            krate
                .pkg_symbols
                .get(&("greet".to_string(), vec!["hello".to_string()]))
                .unwrap(),
            &vec![SlaFnSig {
                name: "greet_answer".to_string(),
                params: Some(vec![]),
            }]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scans_sla_fn_param_types() {
        // S06 fix (muse 35183): external-fn parameter types are
        // scanned from the .sla declaration and translated to .rsa
        // spellings, so call sites can coerce String->Str. A raw
        // SLA `String` parameter must never coerce (probed: a raw
        // `format!` result passes directly), and a multi-line
        // signature yields its name with unknown params.
        let dir = tmp_crate("pkgscan");
        write_file(
            &dir.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\n\n[dependencies]\ns06pkg = { path = \"../s06pkg\" }\n",
        );
        write_file(&dir.join("s06pkg/sa.mod"), "package \"s06pkg\"\n");
        write_file(
            &dir.join("s06pkg/greeter.sla"),
            "fn ext_greet(s: Str) -> i32 {\n    return 0;\n}\nfn raw(s: String) -> i32 {\n    return 0;\n}\nfn mixed(r: Result<Str, i32>, o: Option<Str>) -> i32 {\n    return 0;\n}\nfn multi(\n    a: Str,\n    b: i32,\n) -> i32 {\n    return 0;\n}\n",
        );
        write_file(
            &dir.join("app/src/main.rsa"),
            "use s06pkg::greeter::ext_greet;\nfn main() -> i32 { return ext_greet(\"hi\"); }\n",
        );
        let krate = load_crate(&dir.join("app/src/main.rsa")).unwrap();
        let fns = krate
            .pkg_symbols
            .get(&("s06pkg".to_string(), vec!["greeter".to_string()]))
            .unwrap();
        assert_eq!(
            fns,
            &vec![
                SlaFnSig {
                    name: "ext_greet".to_string(),
                    params: Some(vec!["String".to_string()]),
                },
                SlaFnSig {
                    name: "raw".to_string(),
                    params: Some(vec!["__sla_raw_string".to_string()]),
                },
                SlaFnSig {
                    name: "mixed".to_string(),
                    params: Some(vec![
                        "Result<String, i32>".to_string(),
                        "Option<String>".to_string(),
                    ]),
                },
                SlaFnSig {
                    name: "multi".to_string(),
                    params: None,
                },
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_registry_dependency() {
        let dir = tmp_crate("reg");
        write_file(
            &dir.join("Cargo.toml"),
            "[package]\nname = \"app\"\n\n[dependencies]\nserde = \"1.0\"\n",
        );
        write_file(&dir.join("main.rsa"), "fn main() {}\n");
        let e = load_crate(&dir.join("main.rsa")).unwrap_err();
        assert!(e.to_string().contains("registry version"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_package_without_sa_mod() {
        let dir = tmp_crate("nosamod");
        write_file(
            &dir.join("Cargo.toml"),
            "[package]\nname = \"app\"\n\n[dependencies]\nnope = { path = \"./nope\" }\n",
        );
        write_file(&dir.join("main.rsa"), "fn main() {}\n");
        std::fs::create_dir_all(dir.join("nope")).unwrap();
        let e = load_crate(&dir.join("main.rsa")).unwrap_err();
        assert!(e.to_string().contains("no readable sa.mod"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
