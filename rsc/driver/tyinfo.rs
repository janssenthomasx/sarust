//! rsc_driver::tyinfo.
use crate::util::{local_name, trunc};
use rustc_abi::{HasDataLayout, TagEncoding, VariantIdx, Variants};
use rustc_middle::mir::interpret::GlobalId;
use rustc_middle::mir::{Body, Const, ConstOperand, Operand, Place};
use rustc_middle::ty::{ConstKind, Mutability, Ty, TyCtxt, TyKind};
use rustc_middle::ty;
use rustc_span::DUMMY_SP;

/// SA-side description of an enum's tag field, shared by the Aggregate
/// (construct) and Discriminant (test) JSON records. `offset`/`size` are
/// the raw byte offset and width of the tag cell; `value` is the in-memory
/// tag for the aggregate's variant (None for an implicitly encoded niche
/// variant, which writes no tag). `untagged_variant` and the `niche_*`
/// fields let mir2sa decode a niche-encoded discriminant instead of
/// comparing the raw tag word against the variant index.
#[derive(Debug, Clone)]
pub struct EnumTag {
    pub offset: u64,
    pub size: u64,
    pub value: Option<u64>,
    pub untagged_variant: Option<u32>,
    pub niche_start: Option<u64>,
    pub niche_first: Option<u32>,
    pub niche_last: Option<u32>,
}

/// The tag layout of enum `ty` (None for non-enums or when the layout is
/// unavailable). `variant` selects the aggregate tag value; discriminant
/// extraction passes None.
pub fn enum_tag_info<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    variant: Option<VariantIdx>,
) -> Option<EnumTag> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let layout = tcx
        .layout_of(ty::PseudoCanonicalInput { typing_env, value: ty })
        .ok()?;
    let (tag, tag_encoding, tag_field, _variant_count) = match layout.variants {
        Variants::Multiple { tag, tag_encoding, tag_field, .. } => (tag, tag_encoding, tag_field, 0),
        _ => return None,
    };
    let offset = layout.fields.offset(tag_field.as_usize()).bytes();
    let size = tag.primitive().size(tcx.data_layout()).bytes();
    let (untagged_variant, niche_start, niche_first, niche_last) = match tag_encoding {
        TagEncoding::Direct => (None, None, None, None),
        TagEncoding::Niche { untagged_variant, niche_variants, niche_start } => (
            Some(untagged_variant.as_u32()),
            Some(niche_start as u64),
            Some(niche_variants.start.as_u32()),
            Some(niche_variants.last.as_u32()),
        ),
    };
    let value = match variant {
        Some(variant_idx) => match tag_encoding {
            TagEncoding::Direct => {
                let discr = ty.discriminant_for_variant(tcx, variant_idx)?;
                Some(discr.val as u64)
            }
            TagEncoding::Niche { untagged_variant, niche_variants, niche_start } => {
                if variant_idx == untagged_variant {
                    None
                } else {
                    let relative = variant_idx.as_u32() - niche_variants.start.as_u32();
                    Some((niche_start as u64) + relative as u64)
                }
            }
        },
        None => None,
    };
    Some(EnumTag {
        offset,
        size,
        value,
        untagged_variant,
        niche_start,
        niche_first,
        niche_last,
    })
}

/// Resolve a MIR const to a `Const::Val` when possible.
///
/// After monomorphization most consts arrive evaluated, but const items that
/// escaped substitution stay `Const::Unevaluated` — and the backend can only
/// read the Debug text of a `Val`, so those became unresolvable-const gaps.
/// `const_eval_global_id` runs the compiler's own evaluator on the item's
/// DefId; on success the backend gets the value form. Failure (generic params,
/// unsupported ops, post-mono leftovers) returns the original const untouched:
/// extraction must never die or ICE.
pub fn resolve_const<'tcx>(tcx: TyCtxt<'tcx>, c: &Const<'tcx>) -> Const<'tcx> {
    let Const::Unevaluated(uc, _) = c else {
        return *c;
    };
    let instance = ty::Instance::new_raw(uc.def, uc.args);
    let cid = GlobalId { instance, promoted: uc.promoted };
    let typing_env = ty::TypingEnv::fully_monomorphized();
    // Returns a `ConstValue` (not a `Const`): wrap it with the operand's own
    // type so the backend sees the same `Val(...)` shape it parses elsewhere.
    match tcx.const_eval_global_id(typing_env, cid, DUMMY_SP) {
        Ok(v) => {
            let ty = match c {
                Const::Unevaluated(_, t) => *t,
                _ => return *c,
            };
            Const::Val(v, ty)
        }
        Err(_) => *c,
    }
}

/// Byte-literal payload for a slice constant (`Const::Val` with
/// `ConstValue::Slice`): (bytes, len), else None.
///
/// Covers `&str` and byte containers (`&[u8; N]`, `&[u8]`, `&u8`): both are
/// laid out as a fat pointer (ptr,len) and both are materialized by the
/// backend as an inline byte buffer plus a double store, so the payload is
/// what matters, not the pointee's Rust type. UTF-8 is NOT required (byte
/// arrays are arbitrary); for `&str` rustc guarantees validity anyway.
/// `meta` carries the element count for both str and `[u8; N]`, and is
/// clamped to the allocation size so `get_bytes_unchecked` stays in range.
pub fn str_const_bytes<'a>(tcx: TyCtxt<'a>, c: &Const<'a>) -> Option<(&'a [u8], u64)> {
    use rustc_abi::Size;
    use rustc_middle::mir::interpret::{AllocRange, GlobalAlloc, Scalar};
    let (cval, ty) = match c {
        Const::Val(v, ty) => (*v, *ty),
        _ => return None,
    };
    match ty.kind() {
        // `&str`, `&[u8; N]`, `&[u8]`, `&u8` — every fat/thin pointer to a
        // byte container whose payload the backend inlines.
        TyKind::Ref(_, inner, Mutability::Not) => match inner.kind() {
            TyKind::Str | TyKind::Slice(_) | TyKind::Array(..) => {}
            TyKind::Uint(ty::UintTy::U8) => {}
            _ => return None,
        },
        _ => return None,
    }
    // Three shapes carry a byte payload (nightly ConstValue):
    // - `Slice { alloc_id, meta }`: unsized pointee (`&str`, `&[u8]`), meta
    //   is the element count;
    // - `Scalar::Alloc(id)`: sized pointee (`&[u8; 7]`) — a thin pointer to
    //   the start of the allocation, length from the pointee's layout;
    // - anything else: no payload (ints, floats, ZeroSized).
    let pointee = match ty.kind() {
        TyKind::Ref(_, inner, _) => *inner,
        _ => return None,
    };
    let (alloc_id, start, want) = match cval {
        rustc_middle::mir::ConstValue::Slice { alloc_id, meta } => (alloc_id, Size::ZERO, meta),
        rustc_middle::mir::ConstValue::Scalar(s) => {
            // Thin pointer into a static allocation. `try_to_scalar_int`
            // yields `Err(Scalar<AllocId>)` for a relative-offset pointer,
            // which carries the AllocId and the byte offset.
            let (prov, offset) = match s.try_to_scalar_int() {
                Ok(_) => return None,               // plain integer, no payload
                Err(Scalar::Ptr(p, _)) => p.into_raw_parts(),
                Err(Scalar::Int(_)) => return None, // erased int, no payload
            };
            let typing_env = ty::TypingEnv::fully_monomorphized();
            let lay = tcx
                .layout_of(ty::PseudoCanonicalInput { typing_env, value: pointee })
                .ok()?;
            (prov, offset, lay.layout.size.bytes())
        }
        _ => return None,
    };
    let mem = match tcx.global_alloc(alloc_id) {
        GlobalAlloc::Memory(m) => m,
        _ => return None,
    };
    // Clamp to the real allocation: `get_bytes_unchecked` trusts the range.
    let avail = mem.inner().size().bytes().saturating_sub(start.bytes());
    let n = want.min(avail);
    let bytes = mem
        .inner()
        .get_bytes_unchecked(AllocRange { start, size: Size::from_bytes(n) });
    Some((bytes, n))
}

/// Init bytes for a static allocation behind a raw-pointer const
/// (`Val(Scalar(allocN), *mut T)` / `*const T`, e.g. 118's static mut
/// COUNTER address): (pointee size, init bytes from offset 0).
/// Only scalar pointees (int/uint/float/bool/char, incl. 128-bit) are
/// routed: their bytes are plain data. Composite/array pointees stay
/// loud (their allocation bytes can carry pointer provenance that SA
/// cannot materialize; a future lane can add a relocation-checked walk).
/// Two allocation shapes:
/// - Memory: the allocation already holds the bytes (read them).
/// - Static (lazy, not yet computed): evaluate the static's initializer
///   with the compiler's own static query; the resulting allocation
///   holds the initializer's bytes. Anything else (unevaluatable, Function
///   / VTable / TypeId allocations, non-zero offsets, ZSTs) returns
///   None (the caller keeps the old loud path).
pub fn static_init_bytes<'a>(tcx: TyCtxt<'a>, c: &Const<'a>) -> Option<(usize, Vec<u8>)> {
    use rustc_abi::Size;
    use rustc_middle::mir::interpret::{AllocRange, GlobalAlloc, Scalar};
    let (cval, ty) = match c {
        Const::Val(v, ty) => (*v, *ty),
        _ => return None,
    };
    let pointee = match ty.kind() {
        TyKind::RawPtr(inner, _) => *inner,
        _ => return None,
    };
    match pointee.kind() {
        TyKind::Uint(_) | TyKind::Int(_) | TyKind::Float(_) | TyKind::Bool | TyKind::Char => {}
        _ => return None,
    }
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let size = tcx
        .layout_of(ty::PseudoCanonicalInput { typing_env, value: pointee })
        .ok()?
        .layout
        .size
        .bytes() as usize;
    if size == 0 {
        return None;
    }
    let (alloc_id, offset) = match cval {
        rustc_middle::mir::ConstValue::Scalar(s) => match s.try_to_scalar_int() {
            Err(Scalar::Ptr(p, _)) => p.into_raw_parts(),
            _ => return None,
        },
        _ => return None,
    };
    if offset != Size::ZERO {
        return None;
    }
    match tcx.global_alloc(alloc_id) {
        GlobalAlloc::Memory(m) => {
            let avail = m.inner().size().bytes() as usize;
            if avail < size {
                return None;
            }
            Some((
                size,
                m.inner()
                    .get_bytes_unchecked(AllocRange {
                        start: Size::ZERO,
                        size: Size::from_bytes(size as u64),
                    })
                    .to_vec(),
            ))
        }
        GlobalAlloc::Static(did) => {
            // The lazy static's initializer, evaluated by the compiler's
            // own static query (const_eval_poly must not be called on a
            // static DefId: it panics on the static assertion). The
            // allocation holds the initializer's bytes; the scalar-only
            // gate above keeps those bytes plain data.
            let alloc = tcx.eval_static_initializer(did).ok()?;
            let mem = alloc.inner();
            let avail = mem.size().bytes() as usize;
            if avail < size {
                return None;
            }
            Some((
                size,
                mem.get_bytes_unchecked(AllocRange {
                    start: Size::ZERO,
                    size: Size::from_bytes(size as u64),
                })
                .to_vec(),
            ))
        }
        _ => return None,
    }
}

pub fn operand_ty_short<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, op: &Operand<'tcx>) -> String {
    use rustc_middle::ty::{FloatTy, IntTy, UintTy};
    let ty = match op {
        Operand::Copy(p) | Operand::Move(p) => p.ty(&body.local_decls, tcx).ty,
        Operand::Constant(c) => match c.const_ {
            Const::Val(_, ty) => ty,
            Const::Ty(ty, _) => ty,
            _ => return "?".to_string(),
        },
        _ => return "?".to_string(),
    };
    match ty.kind() {
        TyKind::Uint(u) => match u {
            UintTy::U8 => "u8".to_string(), UintTy::U16 => "u16".to_string(),
            UintTy::U32 => "u32".to_string(), UintTy::U64 => "u64".to_string(),
            UintTy::U128 => "u128".to_string(), UintTy::Usize => "usize".to_string(),
        },
        TyKind::Int(i) => match i {
            IntTy::I8 => "i8".to_string(), IntTy::I16 => "i16".to_string(),
            IntTy::I32 => "i32".to_string(), IntTy::I64 => "i64".to_string(),
            IntTy::I128 => "i128".to_string(), IntTy::Isize => "isize".to_string(),
        },
        TyKind::Float(f) => match f {
            FloatTy::F16 => "f16".to_string(), FloatTy::F32 => "f32".to_string(),
            FloatTy::F64 => "f64".to_string(), FloatTy::F128 => "f128".to_string(),
        },
        TyKind::Bool => "bool".to_string(),
        TyKind::Char => "char".to_string(),
        TyKind::Ref(..) => "&".to_string(),
        TyKind::RawPtr(..) => "*".to_string(),
        _ => trunc(format!("{:?}", ty), 30),
    }
}

pub fn ty_sa_sig_opt(ty: Ty<'_>) -> Option<String> {
    use rustc_middle::ty::{FloatTy, IntTy, UintTy};
    if ty.is_unit() {
        return Some("void".to_string());
    }
    Some(
        match ty.kind() {
            TyKind::Uint(u) => match u {
                UintTy::U8 => "u8",
                UintTy::U16 => "u16",
                UintTy::U32 => "u32",
                UintTy::U64 => "u64",
                UintTy::Usize => "u64",
                UintTy::U128 => return None,
            },
            TyKind::Int(i) => match i {
                IntTy::I8 => "i8",
                IntTy::I16 => "i16",
                IntTy::I32 => "i32",
                IntTy::I64 => "i64",
                IntTy::Isize => "i64",
                IntTy::I128 => return None,
            },
            TyKind::Float(f) => match f {
                FloatTy::F16 | FloatTy::F32 => "f32",
                FloatTy::F64 | FloatTy::F128 => "f64",
            },
            TyKind::Bool => "u8",
            TyKind::Char => "u32",
            _ => "ptr",
        }
        .to_string(),
    )
}

/// True when a place's type is zero-sized (borrowing it needs no storage;
/// the value carries no data). Resolution failure -> false (loud elsewhere).
pub fn place_is_zst<'a>(tcx: TyCtxt<'a>, body: &Body<'a>, p: &Place<'a>) -> bool {
    use rustc_middle::ty::{PseudoCanonicalInput, TypingEnv};
    let ty = p.ty(&body.local_decls, tcx).ty;
    let env = TypingEnv::fully_monomorphized();
    tcx.layout_of(PseudoCanonicalInput { typing_env: env, value: ty })
        .map(|l| l.size.bytes() == 0)
        .unwrap_or(false)
}

/// Callee signature for a call operand: (param SA-tys, ret SA-ty).
/// FnDef (incl. trait-method desugars like `FnMut::call_mut`) resolves via
/// `fn_sig`; any unrepresentable part (128-bit ints) yields None and the
/// backend goes loud (no typed `@extern` can be declared).
pub fn fn_operand_sig(tcx: TyCtxt<'_>, op: &Operand<'_>) -> Option<(Vec<String>, String)> {
    fn sig_of(tcx: TyCtxt<'_>, def_id: &rustc_hir::def_id::DefId) -> Option<(Vec<String>, String)> {
        let sig = tcx.fn_sig(*def_id).instantiate_identity().skip_binder();
        let mut params = Vec::with_capacity(sig.inputs().len());
        for t in sig.inputs() {
            params.push(ty_sa_sig_opt(*t)?);
        }
        Some((params, ty_sa_sig_opt(sig.output())?))
    }
    if let Operand::Constant(c) = op {
        let c: &ConstOperand<'_> = c;
        // Call funcs arrive as ZST fn items: `Val(ZeroSized, FnDef(did, args))`.
        if let Const::Val(_, ty) = c.const_ {
            if let TyKind::FnDef(def_id, _args) = ty.kind() {
                return sig_of(tcx, def_id);
            }
        }
        if let Const::Ty(_, ct) = c.const_ {
            if let ConstKind::Value(ty::Value { ty, .. }) = ct.kind() {
                if let TyKind::FnDef(def_id, _args) = ty.kind() {
                    return sig_of(tcx, def_id);
                }
            }
        }
    }
    None
}

pub fn aggregate_layout<'tcx>(
    tcx: TyCtxt<'tcx>,
    param_env: ty::ParamEnv<'tcx>,
    body: &Body<'tcx>,
    kind: &rustc_middle::mir::AggregateKind<'tcx>,
    dest: &Place<'tcx>,
    n: usize,
) -> Option<(u64, Vec<u64>)> {
    use rustc_middle::mir::AggregateKind;
    use rustc_middle::ty::PseudoCanonicalInput;
    use rustc_middle::ty::layout::LayoutCx;
    use rustc_middle::ty::TypingEnv;
    // MIR bodies here are destructor-observable monomorphic shapes; generic
    // params have no layout, so resolve under the fully-monomorphized env and
    // fall back (None) on any failure — extraction must never die on layout.
    let _ = param_env;
    let typing_env = TypingEnv::fully_monomorphized();
    let ty = dest.ty(&body.local_decls, tcx).ty;
    let layout = tcx
        .layout_of(PseudoCanonicalInput { typing_env, value: ty })
        .ok()?;
    // Enum payloads live in the variant layout, not the tag layout.
    // Guarded to real ADTs: for_variant bugs on non-ADT types.
    let layout = match kind {
        AggregateKind::Adt(_, variant_idx, ..) if matches!(ty.kind(), TyKind::Adt(..)) => {
            let cx = LayoutCx::new(tcx, typing_env);
            layout.for_variant(&cx, *variant_idx)
        }
        _ => layout,
    };
    // Primitive has no fields (offset() would panic); unions overlap all
    // fields at 0, which the alloc+store model cannot express — both fall
    // back to the v1 heuristic downstream.
    if !matches!(
        layout.fields,
        rustc_abi::FieldsShape::Arbitrary { .. } | rustc_abi::FieldsShape::Array { .. }
    ) {
        return None;
    }
    if layout.fields.count() != n {
        return None;
    }
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        offsets.push(layout.fields.offset(i).bytes());
    }
    Some((layout.size.bytes(), offsets))
}

/// Structured projection info for one MIR place (field-precision).
///
/// The driver used to collapse every place to its root local
/// (`place_name`), so a field read `_1.1` arrived in mir.json as plain
/// `_1` and mir2sa rendered the whole buffer pointer as the field value.
/// `place_proj` walks the projection chain under rustc layouts and
/// reports what mir2sa needs to render the place exactly:
///
/// - `off`: with no deref, the total field byte offset from the root
///   buffer; with a deref, the offset from the root buffer to the cell
///   holding the dereferenced pointer (0 when the deref is first).
/// - `off2`: trailing field offset after the deref (0 without one).
/// - `deref` / `deref_first`: the chain holds exactly one `Deref`, and
///   whether it is the first element.
/// - `pty`: SA kind of the projected place: a scalar name (`u64`,
///   `i32`, `u8`, `f64`, ...), `ptr` for a reference/raw-pointer/fn-ptr
///   value (loaded, not added), `buf` for an aggregate/array/tuple
///   value (address = base + offset), `zst` for a zero-sized value
///   (renders as 0). `None` for old/unknown shapes.
/// - `loud`: the chain cannot be resolved exactly (dynamic index,
///   subslice, opaque cast, multiple derefs, unresolvable layout,
///   unmappable final type). mir2sa must render such operands loud,
///   never as a plain root local.
///
/// Projectionless places return the default (no offset, no type, not
/// loud): they keep exactly today's rendering, including generic
/// locals whose layout cannot be resolved.
/// - `deref_last`: the projection's last step is a Deref (the value
///   is the whole pointee buffer, not a field cell): buf values bind
///   the deref resolution itself instead of loading a slot.
#[derive(Clone, Debug, Default)]
pub struct PlaceProj {
    pub off: u64,
    pub off2: u64,
    pub deref: bool,
    pub deref_first: bool,
    pub deref_last: bool,
    pub pty: Option<String>,
    pub loud: bool,
    /// Dynamic index (Index step, last): the index local's name and
    /// the element stride in bytes. None when the chain has no
    /// dynamic index step.
    pub idx_local: Option<String>,
    pub idx_size: u64,
    /// Static index byte offset (fat ConstantIndex, last): bytes from
    /// the deref data pointer (or the base when no deref). A non-fat
    /// static index folds into off/off2 instead and needs no marker.
    pub idx_const: Option<u64>,
    /// Slice from-end index (ConstantIndex from_end on a slice base):
    /// the from-end offset; effective index = len - offset (min_length
    /// is only a length precondition, not part of the index math --
    /// confirmed by slice patterns [-2 of 2] / [-1 of 2] on len 4).
    pub idx_fe: Option<u64>,
    /// A deref in the chain dereferences a fat pointer (slice/str
    /// pointee). Only meaningful together with an index step: plain
    /// fat derefs keep today's rendering (the pair address itself).
    pub fat: bool,
}

fn proj_layout<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Option<rustc_middle::ty::layout::TyAndLayout<'tcx>> {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(ty::PseudoCanonicalInput { typing_env, value: ty })
        .ok()
}

pub fn place_proj<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    place: &Place<'tcx>,
) -> PlaceProj {
    use rustc_middle::mir::ProjectionElem;
    use rustc_middle::ty::layout::LayoutCx;
    let mut out = PlaceProj::default();
    if place.projection.is_empty() {
        return out;
    }
    let mut cur_ty = body.local_decls[place.local].ty;
    // True while every projection step so far is a field of a union:
    // such a chain reads the union storage itself (all fields overlap
    // at offset 0), so it renders as the root local, not as a field
    // cell load. Any deref, downcast, index, or non-union field ends
    // the chain (mixed chains keep the computed offset below).
    let mut only_union_fields = true;
    let mut variant: Option<rustc_middle::ty::layout::TyAndLayout<'tcx>> = None;
    let mut seen_deref = false;
    // Index scope (W1, Jev A: index as the LAST step only): any
    // projection after an index step, a second index step, an index
    // through a union field (unverified union storage), or an index
    // through an aggregate-typed field (the existing buf-crossing rule
    // below already louds those) stays loud.
    let mut seen_index = false;
    let mut saw_union_field = false;
    let mut deref_fat = false;
    // mir2sa stores an aggregate-typed field as a POINTER SLOT in the
    // outer buffer (lower_adt_init stores `^inner`, not inline bytes),
    // so a path that crosses such a field cannot use one total rustc
    // offset: the next step lives in a different buffer. Those paths
    // go loud instead of silently reading the wrong cell.
    let is_buf = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            TyKind::Adt(..) | TyKind::Tuple(..) | TyKind::Array(..)
        )
    };
    let elems: Vec<_> = place.iter_projections().map(|(_, e)| e).collect();
    let n = elems.len();
    let deref_last = elems
        .last()
        .is_some_and(|e| matches!(e, ProjectionElem::Deref));
    for (i, elem) in elems.into_iter().enumerate() {
        match elem {
            ProjectionElem::Field(idx, field_ty) => {
                if seen_index {
                    out.loud = true;
                    return out;
                }
                let lay = match &variant {
                    Some(v) => Some(*v),
                    None => proj_layout(tcx, cur_ty),
                };
                let Some(lay) = lay else {
                    out.loud = true;
                    return out;
                };
                // Unions overlap every field at offset 0, so a union
                // field read is the whole union value (scalar identity
                // when the union local is scalar-stored, a base+0 load
                // when it is buffered): exact, never loud. Other
                // non-Arbitrary/Array shapes (primitives) have no
                // fields and stay loud.
                let is_union = matches!(lay.fields, rustc_abi::FieldsShape::Union(..));
                if is_union {
                    saw_union_field = true;
                }
                if !is_union {
                    only_union_fields = false;
                }
                if !is_union
                    && !matches!(
                        lay.fields,
                        rustc_abi::FieldsShape::Arbitrary { .. }
                            | rustc_abi::FieldsShape::Array { .. }
                    )
                {
                    out.loud = true;
                    return out;
                }
                if idx.index() >= lay.fields.count() {
                    out.loud = true;
                    return out;
                }
                let o = if is_union {
                    0
                } else {
                    lay.fields.offset(idx.index()).bytes()
                };
                if seen_deref {
                    out.off2 += o;
                } else {
                    out.off += o;
                }
                variant = None;
                if is_buf(field_ty) && i + 1 < n {
                    out.loud = true;
                    return out;
                }
                cur_ty = field_ty;
            }
            ProjectionElem::Deref => {
                only_union_fields = false;
                if seen_index {
                    out.loud = true;
                    return out;
                }
                if seen_deref {
                    out.loud = true;
                    return out;
                }
                seen_deref = true;
                out.deref = true;
                out.deref_first = i == 0;
                // Fat when the pointer's pointee is unsized (slice/str):
                // its SA value is a (ptr, len) pair, so an index past
                // this deref reads through the pair's data pointer.
                deref_fat = matches!(
                    cur_ty.kind(),
                    TyKind::Ref(_, inner, _) | TyKind::RawPtr(inner, _)
                        if matches!(inner.kind(), TyKind::Slice(..) | TyKind::Str)
                );
                cur_ty = match cur_ty.kind() {
                    TyKind::Ref(_, inner, _) | TyKind::RawPtr(inner, _) => *inner,
                    _ => {
                        out.loud = true;
                        return out;
                    }
                };
                variant = None;
            }
            ProjectionElem::Downcast(_, variant_idx) => {
                only_union_fields = false;
                if seen_index {
                    out.loud = true;
                    return out;
                }
                if !matches!(cur_ty.kind(), TyKind::Adt(..)) {
                    out.loud = true;
                    return out;
                }
                let Some(lay) = proj_layout(tcx, cur_ty) else {
                    out.loud = true;
                    return out;
                };
                let typing_env = ty::TypingEnv::fully_monomorphized();
                let cx = LayoutCx::new(tcx, typing_env);
                variant = Some(lay.for_variant(&cx, variant_idx));
            }
            ProjectionElem::Index(idx_local) => {
                only_union_fields = false;
                if seen_index || saw_union_field {
                    out.loud = true;
                    return out;
                }
                seen_index = true;
                let (elem_ty, stride) = match cur_ty.kind() {
                    TyKind::Array(elem, _) | TyKind::Slice(elem) => {
                        let Some(l) = proj_layout(tcx, *elem) else {
                            out.loud = true;
                            return out;
                        };
                        (*elem, l.size.bytes())
                    }
                    _ => {
                        out.loud = true;
                        return out;
                    }
                };
                out.idx_local = Some(local_name(idx_local));
                out.idx_size = stride;
                out.fat = seen_deref && deref_fat;
                cur_ty = elem_ty;
            }
            ProjectionElem::ConstantIndex { offset, min_length: _min_length, from_end } => {
                only_union_fields = false;
                if seen_index || saw_union_field {
                    out.loud = true;
                    return out;
                }
                seen_index = true;
                // (element type, stride, array length when known).
                // Array length comes from the rustc layout (size /
                // stride), never from const-eval: arrays carry no
                // padding beyond the element stride.
                let (elem_ty, stride, arr_len) = match cur_ty.kind() {
                    TyKind::Array(elem, _) => {
                        let Some(l) = proj_layout(tcx, *elem) else {
                            out.loud = true;
                            return out;
                        };
                        let stride = l.size.bytes();
                        let arr_len = if stride == 0 {
                            None // ZST: every index is byte 0, no length math.
                        } else {
                            match proj_layout(tcx, cur_ty) {
                                Some(al) if al.size.bytes() % stride == 0 => {
                                    Some(al.size.bytes() / stride)
                                }
                                _ => {
                                    out.loud = true;
                                    return out;
                                }
                            }
                        };
                        (*elem, stride, arr_len)
                    }
                    TyKind::Slice(elem) => {
                        let Some(l) = proj_layout(tcx, *elem) else {
                            out.loud = true;
                            return out;
                        };
                        (*elem, l.size.bytes(), None)
                    }
                    _ => {
                        out.loud = true;
                        return out;
                    }
                };
                if stride == 0 {
                    // Zero-sized elements: the byte offset is always 0.
                } else if from_end {
                    match arr_len {
                        Some(len) => {
                            // Array: static. rustc from-end semantics
                            // (slice patterns [-2 of 2] / [-1 of 2] on
                            // len 4): element at len - offset.
                            if offset == 0 || offset > len {
                                out.loud = true;
                                return out;
                            }
                            let idx = len - offset;
                            let bytes = idx * stride;
                            if seen_deref {
                                out.off2 += bytes;
                            } else {
                                out.off += bytes;
                            }
                        }
                        None => {
                            // Slice: dynamic from the fat length; a
                            // fat deref is mandatory (a thin pointer
                            // cannot point at a slice).
                            if !seen_deref || !deref_fat || offset == 0 {
                                out.loud = true;
                                return out;
                            }
                            out.idx_fe = Some(offset);
                            out.idx_size = stride;
                            out.fat = true;
                        }
                    }
                } else if seen_deref && deref_fat {
                    // Fat static index: keep the step explicit so the
                    // backend loads the pair's data pointer first; a
                    // fold into off2 would load from the pair address.
                    out.idx_const = Some(offset.saturating_mul(stride));
                    out.idx_size = stride;
                    out.fat = true;
                } else {
                    let bytes = offset.saturating_mul(stride);
                    if seen_deref {
                        out.off2 += bytes;
                    } else {
                        out.off += bytes;
                    }
                }
                cur_ty = elem_ty;
            }
            ProjectionElem::Subslice { .. } => {
                // A subslice is a fat slice value, not a scalar load:
                // stays loud (Jev A scope).
                out.loud = true;
                return out;
            }
            _ => {
                out.loud = true;
                return out;
            }
        }
    }
    // A pure union-field chain is the root local itself: report no
    // projection at all, so mir2sa renders the plain root local
    // (the pre-field-precision rendering, which is exact here because
    // a union field has no cell of its own). Reporting off=0/pty=buf
    // instead would make mir2sa load a field cell that does not exist.
    if only_union_fields {
        return PlaceProj::default();
    }
    let Some(final_lay) = proj_layout(tcx, cur_ty) else {
        out.loud = true;
        return out;
    };
    if final_lay.size.bytes() == 0 {
        out.pty = Some("zst".to_string());
    } else {
        out.pty = match cur_ty.kind() {
            TyKind::Uint(_) | TyKind::Int(_) | TyKind::Float(_)
            | TyKind::Bool | TyKind::Char => ty_sa_sig_opt(cur_ty),
            TyKind::Ref(..) | TyKind::RawPtr(..) | TyKind::FnPtr(..) => {
                Some("ptr".to_string())
            }
            TyKind::Adt(..) | TyKind::Tuple(..) | TyKind::Array(..) => {
                Some("buf".to_string())
            }
            _ => None,
        };
        if out.pty.is_none() {
            out.loud = true;
        }
    }
    // Aggregate-typed index elements have two live storage shapes
    // (inline bytes for const-init arrays, pointer slots for ADT-path
    // arrays); one pty cannot tell them apart, so they stay loud.
    if seen_index && out.pty.as_deref() == Some("buf") {
        out.loud = true;
    }
    out.deref_last = deref_last;
    out
}
