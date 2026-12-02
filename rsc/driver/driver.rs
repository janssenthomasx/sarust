//! sars: real rustc_private driver — `.rs -> MIR -> mir.json`.
//!
//! Official compiler does 100% checking (parse/resolve/hir/typeck/borrowck);
//! we only hijack the resulting MIR in `after_analysis` and dump the stable
//! mir.json subset consumed by `mir2sa lower`. No codegen runs
//! (`Compilation::Stop`). If borrowck/typeck reported errors, no mir.json is
//! written (zero-error backend input, guaranteed).
//!
//! Build (needs nightly + rustc-dev, both present):
//!   ./build.sh
//! Run:
//!   ./target/sars --edition 2021 /tmp/rsc_demo/src/main.rs \
//!       --rsc-out /tmp/driver.mir.json --crate-type bin

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_ast;
extern crate rustc_abi;
extern crate rustc_span;

use rustc_driver::{Callbacks, Compilation, compiler_entrypoint};
use rustc_hir::def::DefKind;
use rustc_interface::interface::Compiler;
use rustc_middle::ty::TyCtxt;

use crate::emit::body_json;
use crate::util::esc;

struct RscCallbacks {
    out: String,
}

mod emit;
mod place;
mod tyinfo;
mod util;

impl Callbacks for RscCallbacks {
    fn after_analysis<'tcx>(&mut self, _compiler: &Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        if tcx.dcx().err_count() > 0 {
            eprintln!("sars: analysis had errors; refusing to emit mir.json");
            std::process::exit(1);
        }
        // Crate name for link identity: local def paths are crate-relative
        // (e.g. `m1::compute`), while cross-crate call paths are qualified
        // (`mylib::triple`); mir2sa link prefixes local paths with this name.
        let krate = tcx.crate_name(rustc_span::def_id::LOCAL_CRATE).to_string();
        let mut out = String::from("{\"source\": \"rsc_driver (rustc_private, real MIR)\", \"crate\": \"");
        esc(&krate, &mut out);
        out.push_str("\", \"functions\": [");
        let mut first = true;
        for owner in tcx.hir_body_owners() {
            let did = owner.to_def_id();
            // `optimized_mir` panics on constants ("do not use optimized_mir
            // for constants"): route consts/statics through `mir_for_ctfe`,
            // skip bodies with no MIR at all.
            let body = match tcx.def_kind(did) {
                DefKind::Const | DefKind::AssocConst | DefKind::AnonConst | DefKind::Static { .. } => {
                    tcx.mir_for_ctfe(did)
                }
                DefKind::GlobalAsm => continue,
                _ => tcx.optimized_mir(did),
            };
            let path = tcx.def_path_str(did);
            let short = path.rsplit("::").next().unwrap_or(&path);
            if !first {
                out.push_str(", ");
            }
            first = false;
            body_json(tcx, tcx.param_env(did), short, &path, body, &mut out);
        }
        out.push_str("]}");
        let approx = out.matches("RuntimeChecks-unsupported").count();
        if let Err(e) = std::fs::write(&self.out, &out) {
            eprintln!("sars: write {}: {}", self.out, e);
            std::process::exit(1);
        }
        eprintln!("sars: wrote {} APPROX={}", self.out, approx);
        Compilation::Stop
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().collect();
    let mut out = String::from("out.mir.json");
    let mut rustc_args: Vec<String> = vec![raw.get(0).cloned().unwrap_or_else(|| "sars".to_string())];
    let mut i = 1;
    while i < raw.len() {
        if raw[i] == "--rsc-out" {
            i += 1;
            if let Some(v) = raw.get(i) {
                out = v.clone();
            }
        } else {
            rustc_args.push(raw[i].clone());
        }
        i += 1;
    }
    let mut cb = RscCallbacks { out };
    compiler_entrypoint(&rustc_args, &mut cb);
}
