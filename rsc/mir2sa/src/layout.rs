//! mir2sa::layout.
use crate::const_util::{array_elem_size, const_array_elem, const_elem_ty, sa_scalar_ty, scalar_hex_value};
use crate::mir::{AdtLayout, EnumTag, Operand, STR_INLINE_MAX};
use crate::render_util::field_value_named;

/// `(((*_46).1: ...).0: [i32; 3])` lowers to sla-style `alloc` + `store`
/// (cf. `sci/sa_std/alloc/vec.sa`: `buf = alloc bytes`,
/// `store base+off, v as u64`). Returns SA lines or None (caller keeps it
/// UNSUPPORTED: non-const elems, unknown layout, count mismatch).
pub fn lower_array_init(bid: &str, dest_place: &str, elems: &[Operand]) -> Option<Vec<String>> {
    let lb = dest_place.rfind('[')?;
    let rb = dest_place[lb..].find(']')? + lb;
    let inner = &dest_place[lb + 1..rb];
    let mut parts = inner.split(';');
    let ty = parts.next()?.trim();
    let n: usize = parts.next()?.trim().parse().ok()?;
    if parts.next().is_some() || n != elems.len() {
        return None;
    }
    let size = array_elem_size(ty)?;
    let sa_ty = sa_scalar_ty(ty);
    let mut vals = Vec::with_capacity(elems.len());
    for e in elems {
        match e {
            Operand::Const { value, .. } => {
                vals.push(const_array_elem(value, ty, size)?);
            }
            Operand::Conflict { .. } => return None, // join-ambiguous: loud.
            _ => return None, // Moves/Copies must stay visible; never hide them in a store.
        }
    }
    let base = format!("_agg_{}", bid);
    let mut lines = vec![
        format!("// aggregate {} init {}", dest_place.trim(), inner.trim()),
        format!("{} = alloc {}", base, n * size),
    ];
    for (i, v) in vals.iter().enumerate() {
        lines.push(format!("store {}+{}, {} as {}", base, i * size, v, sa_ty));
    }
    Some(lines)
}

pub fn align_agg_offset(offset: usize, size: usize) -> usize {
    // Mirrors sla alignAggregateOffset: only 8-byte fields force alignment.
    if size == 8 { (offset + 7) & !7 } else { offset }
}

/// Generic Adt (struct/tuple/range/enum-payload) lowering to sla-style
/// `alloc` + per-field `store` (cf. `sci/sa_std/alloc/vec.sa`).
/// Layout mirrors `sa_plugin_sla` tuple/struct ABI (packed except 8-byte
/// alignment). Move elements stay visible as `^p`; Const elements are
/// decimalized; unknown-typed Moves/Copies default to 8-byte `u64` slots
/// (sla `else => 8`). Zero-sized Consts (`Val(ZeroSized, …)`: PhantomData,
/// PhantomPinned) occupy 0 bytes and emit no store (exact, per Rust layout).
/// `&str` literal Consts (driver-resolved `str_bytes`, ≤64B) materialize an
/// inline byte buffer plus a (ptr,len) fat-pointer double store per slice.sal.
/// Returns SA lines bound to `dest`, or None.
pub fn lower_adt_init(
    bid: &str,
    dest: &str,
    dest_place: &str,
    elems: &[Operand],
    layout: Option<&AdtLayout>,
) -> Option<Vec<String>> {
    lower_adt_init_tagged(bid, dest, dest_place, elems, layout, None)
}

/// Same as `lower_adt_init`, plus an enum tag record (`tag` is present
/// only for enum aggregates). A tagged aggregate may carry fewer payload
/// fields than two (or none at all): the tag is the whole value then.
pub fn lower_adt_init_tagged(
    bid: &str,
    dest: &str,
    dest_place: &str,
    elems: &[Operand],
    layout: Option<&AdtLayout>,
    tag: Option<&EnumTag>,
) -> Option<Vec<String>> {
    if elems.is_empty() && tag.is_none() {
        return None;
    }
    if elems.len() == 1 && tag.is_none() {
        return None;
    }
    let mut plans: Vec<FieldPlan> = Vec::with_capacity(elems.len());
    // Field-precision preamble: projected elems load their field value
    // into a fresh temp before the alloc; Copy temps are freed right
    // after their store (stores veto mv_frees, so the free is explicit).
    // Nested buffers stay shared, exactly like today's plain pointer-slot
    // elems; deep-copying nested aggregates is out of scope.
    let mut pre: Vec<String> = vec![];
    let mut free_after: Vec<Option<String>> = vec![];
    for e in elems {
        match e {
            Operand::Conflict { .. } => return None, // join-ambiguous: loud.
            Operand::Const { value, .. } if value.trim_start().starts_with("Val(ZeroSized") => {
                plans.push(FieldPlan::Store { text: None, sa_ty: "u8", size: 0 });
                free_after.push(None);
            }
            Operand::Const { value, str_bytes, str_len, .. } => {
                if str_bytes.is_some() {
                    plans.push(plan_str_field(value, str_bytes.as_ref(), *str_len)?);
                    free_after.push(None);
                    continue;
                }
                let (ty, size) = const_elem_ty(value)?;
                let rendered = match ty {
                    "bool" => {
                        if value.trim() == "true" {
                            "1".to_string()
                        } else if value.trim() == "false" {
                            "0".to_string()
                        } else {
                            let n = scalar_hex_value(value, "bool")?;
                            ((n != 0) as u8).to_string()
                        }
                    }
                    _ => const_array_elem(value, ty, size)?,
                };
                plans.push(FieldPlan::Store { text: Some(rendered), sa_ty: sa_scalar_ty(ty), size });
                free_after.push(None);
            }
            Operand::Move { place, off, off2: _, deref, deref_first: _, pty, proj_loud, .. } => {
                if *proj_loud || ((*off != 0 || *deref) && pty.is_none()) {
                    return None;
                }
                if *off != 0 || *deref {
                    let tmp = format!("_fld_{}_{}_{}", bid, dest, plans.len());
                    pre.extend(field_value_named(e, &tmp));
                    plans.push(FieldPlan::Store { text: Some(format!("^{}", tmp)), sa_ty: "u64", size: 8 });
                    free_after.push(None);
                } else {
                    plans.push(FieldPlan::Store { text: Some(format!("^{}", place)), sa_ty: "u64", size: 8 });
                    free_after.push(None);
                }
            }
            Operand::Copy { place, off, off2: _, deref, deref_first: _, pty, proj_loud, .. } => {
                if *proj_loud || ((*off != 0 || *deref) && pty.is_none()) {
                    return None;
                }
                if *off != 0 || *deref {
                    let tmp = format!("_fld_{}_{}_{}", bid, dest, plans.len());
                    pre.extend(field_value_named(e, &tmp));
                    plans.push(FieldPlan::Store { text: Some(tmp.clone()), sa_ty: "u64", size: 8 });
                    free_after.push(Some(tmp));
                } else {
                    plans.push(FieldPlan::Store { text: Some(place.clone()), sa_ty: "u64", size: 8 });
                    free_after.push(None);
                }
            }
            Operand::Index { .. } => {
                // Indexed elements load their value into a temp first
                // (loads never consume the base, so the Move/Copy
                // distinction the Index form erases does not matter
                // here); the temp is freed right after its store,
                // exactly like a projected Copy element.
                if crate::render_util::operand_proj_loud(e) {
                    return None;
                }
                let tmp = format!("_fld_{}_{}_{}", bid, dest, plans.len());
                let ipr = crate::render_util::operand_index(e).unwrap();
                pre.extend(crate::render_util::index_value_named(&ipr, &tmp));
                plans.push(FieldPlan::Store { text: Some(tmp.clone()), sa_ty: "u64", size: 8 });
                free_after.push(Some(tmp));
            }
        }
    }
    // v1 footprint (also the all-zero-sized detector).
    let mut v1_total = 0usize;
    for p in &plans {
        v1_total = align_agg_offset(v1_total, p.align_size());
        v1_total += p.size();
    }
    let tag_write = match tag {
        Some(tag) => {
            let sa_ty = match tag.size {
                1 => "i8",
                2 => "i16",
                4 => "i32",
                8 => "i64",
                _ => return None,
            };
            match tag.value {
                // SA literals are signed i64: a niche tag value above
                // i64::MAX (e.g. the String null niche 2^64-1) is
                // written as -1, matching the runtime's own store.
                Some(value) => Some((tag.offset, value as i64, sa_ty)),
                None => None,
            }
        }
        None => None,
    };
    let tag_end = tag.map(|t| t.offset + t.size).unwrap_or(0);
    if v1_total == 0 && tag_end == 0 {
        // All fields zero-sized: no storage, bind a null marker (exact).
        return Some(vec![
            format!("// aggregate Adt init @ {} (all fields zero-sized)", dest_place.trim()),
            format!("{} = 0", dest),
        ]);
    }
    // p_layout v2: driver-supplied rustc offsets win when the arity matches.
    // They may be non-ascending (reordered fields) or non-zero-based (enum
    // payload after the tag gap) — both exact, used verbatim. Per-element
    // rendering still comes from the v1 plans above (Const decimalized via
    // its own suffix, Move/Copy as u64 slots with `^` visible).
    let (total, offsets, origin) = match layout {
        Some(l) if l.offsets.len() == elems.len() && l.size > 0 => {
            (l.size as usize, l.offsets.iter().map(|o| *o as usize).collect(), "p_layout v2: rustc layout")
        }
        _ => {
            let mut v1 = Vec::with_capacity(plans.len());
            let mut off = 0usize;
            for p in &plans {
                off = align_agg_offset(off, p.align_size());
                v1.push(off);
                off += p.size();
            }
            (off, v1, "p_layout v1: sla tuple/struct ABI")
        }
    };
    let total = v1_total.max(total);
    let total = total.max(tag.as_ref().map_or(0, |t| (t.offset + t.size) as usize));
    let total = if total == 0 { tag.map_or(0, |t| t.size as usize) } else { total };
    let base = format!("_agg_{}", bid);
    let origin_comment = match tag {
        Some(t) if t.value.is_some() => {
            format!("{} ({}; enum tag {} store)", origin, dest_place.trim(), t.offset)
        }
        Some(_) => format!("{} ({}; niche-encoded tag via payload)", origin, dest_place.trim()),
        None => format!("{} ({})", origin, dest_place.trim()),
    };
    let mut lines = pre;
    lines.push(format!("// aggregate Adt init @ {}", origin_comment));
    lines.push(format!("{} = alloc {}", base, total));
    if let Some((off, value, sa_ty)) = tag_write {
        lines.push(format!("store {}+{}, {} as {}", base, off, value, sa_ty));
    }
    for (i, p) in plans.iter().enumerate() {
        match p {
            FieldPlan::Store { text: Some(v), sa_ty, .. } => {
                lines.push(format!("store {}+{}, {} as {}", base, offsets[i], v, sa_ty));
                if let Some(tmp) = free_after.get(i).and_then(|x| x.as_ref()) {
                    lines.push(format!("!{}", tmp));
                }
            }
            FieldPlan::Store { text: None, .. } => {}
            FieldPlan::StrLit { bytes } => {
                // Byte buffer + fat-pointer (ptr,len) per slice.sal layout.
                let buf = format!("_str_{}_{}", bid, i);
                lines.push(format!("{} = alloc {}", buf, bytes.len()));
                for (j, b) in bytes.iter().enumerate() {
                    lines.push(format!("store {}+{}, {} as u8", buf, j, b));
                }
                lines.push(format!("store {}+{}, {} as ptr", base, offsets[i], buf));
                lines.push(format!("store {}+{}, {} as u64", base, offsets[i] + 8, bytes.len()));
            }
        }
    }
    lines.push(format!("{} = {}", dest, base));
    Some(lines)
}

/// One aggregate field's lowering plan.
pub enum FieldPlan {
    /// Single `store` (text None = ZST, occupies 0B, emits nothing).
    Store { text: Option<String>, sa_ty: &'static str, size: usize },
    /// `&str` literal: byte buffer + fat-pointer (ptr,len) double store.
    /// 16B wide, 8B aligned (Slice_ptr=+0, Slice_len=+8 per slice.sal).
    StrLit { bytes: Vec<u64> },
}

impl FieldPlan {
    fn size(&self) -> usize {
        match self {
            FieldPlan::Store { size, .. } => *size,
            FieldPlan::StrLit { .. } => 16,
        }
    }
    fn align_size(&self) -> usize {
        match self {
            FieldPlan::Store { size, .. } => *size,
            FieldPlan::StrLit { .. } => 8,
        }
    }
}

/// Plan a `&str` literal field: byte buffer preamble + (ptr,len) stores.
/// Gate: driver-resolved bytes, len within STR_INLINE_MAX, counts agree.
/// Anything else -> None (caller stays loud UNSUPPORTED).
pub fn plan_str_field(value: &str, str_bytes: Option<&Vec<u64>>, str_len: Option<u64>) -> Option<FieldPlan> {
    let bytes = str_bytes?;
    let len = str_len?;
    if len > STR_INLINE_MAX || bytes.len() as u64 != len {
        return None;
    }
    // Sanity: the Debug text must name a string slice (never trust blindly).
    if !(value.contains("str") || value.contains("Slice")) {
        return None;
    }
    Some(FieldPlan::StrLit { bytes: bytes.clone() })
}

/// Plan a byte-literal const in VALUE position (`_x = &[u8; K]`): inline the
/// payload into a fresh buffer and bind its (thin) address.
///
/// SIZED pointees only: `&[u8; K]` is a thin pointer, so one register holds
/// it. A `str` / `[u8]` pointee is a FAT pointer (ptr+len) and cannot live in
/// one SA register — those stay loud (the aggregate path stores the pair into
/// a field instead). Gate: driver-resolved bytes, len within STR_INLINE_MAX,
/// counts agree, and the Debug text names a sized `[u8; K]` pointee.
pub fn plan_const_bytes(
    dest: &str,
    bid: &str,
    idx: usize,
    value: &str,
    str_bytes: Option<&Vec<u64>>,
    str_len: Option<u64>,
) -> Option<Vec<String>> {
    let bytes = str_bytes?;
    let len = str_len?;
    if len == 0 || len > STR_INLINE_MAX || bytes.len() as u64 != len {
        return None;
    }
    // Sized byte array pointee: `[u8; 12]`, `[u8; 4]` (Debug spacing varies).
    let tight: String = value.chars().filter(|c| !c.is_whitespace()).collect();
    if !tight.contains("[u8;") {
        return None;
    }
    let buf = format!("_str_{}_{}", bid, idx);
    let mut lines = vec![format!("{} = alloc {}", buf, bytes.len())];
    for (j, b) in bytes.iter().enumerate() {
        lines.push(format!("store {}+{}, {} as u8", buf, j, b));
    }
    lines.push(format!("{} = {}", dest, buf));
    Some(lines)
}

/// Plan a `&str` / `&[u8]` slice-literal const in a single-register
/// position (value position or a call argument): inline the payload into a
/// byte buffer, then build the (ptr,len) fat-pointer pair in a second
/// buffer and bind its address to `dest`.
///
/// Why the pair address, not the byte-buffer address: the codebase's
/// slice representation is the pair itself (see `plan_str_field` and
/// slice.sal: Slice_ptr=+0, Slice_len=+8; `PtrMetadata` reads `p+8`).
/// A register holding the pair address therefore keeps both components
/// readable by exactly the loads other lowering arms already emit, while
/// a thin byte address would silently drop the length. Callers that only
/// need a thin pointer (sized `&[u8; K]`) keep using `plan_const_bytes`.
///
/// Gate: driver-resolved bytes, 1..=STR_INLINE_MAX bytes, counts agree,
/// and the Debug text names a string/slice value. Empty slices stay loud
/// (no `alloc 0` shape is known-good); over-long or unresolved slices
/// stay loud too. Temp names use the `_sbuf_`/`_spair_` prefixes so they
/// cannot collide with `plan_const_bytes`' `_str_` temps in the same
/// block even when both arms share the block's `mv_idx` counter.
pub fn plan_str_pair(
    dest: &str,
    bid: &str,
    idx: usize,
    value: &str,
    str_bytes: Option<&Vec<u64>>,
    str_len: Option<u64>,
) -> Option<Vec<String>> {
    let bytes = str_bytes?;
    let len = str_len?;
    if len == 0 || len > STR_INLINE_MAX || bytes.len() as u64 != len {
        return None;
    }
    // Sanity: the Debug text must name a string/slice value (never trust blindly).
    if !(value.contains("str") || value.contains("Slice")) {
        return None;
    }
    let buf = format!("_sbuf_{}_{}", bid, idx);
    let pair = format!("_spair_{}_{}", bid, idx);
    let mut lines = vec![format!("{} = alloc {}", buf, bytes.len())];
    for (j, b) in bytes.iter().enumerate() {
        lines.push(format!("store {}+{}, {} as u8", buf, j, b));
    }
    lines.push(format!("{} = alloc 16", pair));
    lines.push(format!("store {}+0, {} as ptr", pair, buf));
    lines.push(format!("store {}+8, {} as u64", pair, bytes.len()));
    lines.push(format!("{} = {}", dest, pair));
    Some(lines)
}

/// FNV-1a 64 of a ThreadLocal def path: the u64 key passed to
/// `sa_thread_local_slot` (see `sci/sa_std/thread_local.sai`). Keeps .sa
/// string-free; collisions across a crate's few TLS statics are impractical.
pub fn tls_key(def: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in def.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
