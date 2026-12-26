use super::entry_transform::{
    find_attr_group_start, find_matching_close, find_numthreads_in_range,
    find_outputtopology_in_range, find_substr, is_in_line_comment, parse_numthreads,
    parse_outputtopology, scan_bracket_block, scan_identifier, skip_whitespace_and_comments,
};
use super::params::{parse_params_items, reclassify_passthrough};
use std::ops::Range;

// ---------------------------------------------------------------------------
// Stage
// ---------------------------------------------------------------------------

/// The shader stage for a virtual entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Compute,
    Vertex,
    Fragment,
    RayGeneration,
    Miss,
    ClosestHit,
    AnyHit,
    Intersection,
    Mesh,
    Amplification,
}

impl Stage {
    pub(super) const fn shader_attr(self) -> &'static str {
        match self {
            Self::Compute => r#"[shader("compute")]"#,
            Self::Vertex => r#"[shader("vertex")]"#,
            Self::Fragment => r#"[shader("fragment")]"#,
            Self::RayGeneration => r#"[shader("raygeneration")]"#,
            Self::Miss => r#"[shader("miss")]"#,
            Self::ClosestHit => r#"[shader("closesthit")]"#,
            Self::AnyHit => r#"[shader("anyhit")]"#,
            Self::Intersection => r#"[shader("intersection")]"#,
            Self::Mesh => r#"[shader("mesh")]"#,
            Self::Amplification => r#"[shader("amplification")]"#,
        }
    }

    pub(super) const fn bindless_like_compute(self) -> bool {
        matches!(
            self,
            Self::Compute | Self::RayGeneration | Self::Mesh | Self::Amplification
        )
    }

    pub(super) const fn payload_inout(self) -> bool {
        matches!(
            self,
            Self::Miss | Self::ClosestHit | Self::AnyHit | Self::Intersection
        )
    }
}

// ---------------------------------------------------------------------------
// Parameter model
// ---------------------------------------------------------------------------

/// Classification of a single parameter in a `[ngpu_*]` entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamKind {
    /// A Ngpu resource handle type → becomes `uniform uint` resource slot resolved via ngpu_*.
    Resource,
    /// A user-defined struct → becomes `uniform uint` resource slot resolved via `ngpu_broadcast`.
    ///
    /// In compute shaders every unrecognised struct is a broadcast (constant buffer).
    /// In vertex/fragment shaders every unrecognised struct *except the last* is a broadcast;
    /// the last one is the stage input and stays as [`ParamKind::PassThrough`].
    Broadcast,
    /// A Ngpu SV wrapper type → becomes an `SV_*`-annotated parameter.
    SystemValue(SvKind),
    /// A plain scalar type (uint, float, int, …) → becomes `uniform T` entry-point parameter.
    Scalar,
    /// Stage input varying / vertex-attribute struct → passed through unchanged.
    PassThrough,
}

/// The kind of system-value a `SystemValue` param maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvKind {
    DispatchThreadId,       // SV_DispatchThreadID  uint3
    GroupThreadId,          // SV_GroupThreadID     uint3
    GroupId,                // SV_GroupID           uint3
    VertexId,               // SV_VertexID          uint
    InstanceId,             // SV_InstanceID        uint
    IsFrontFace,            // SV_IsFrontFace       bool
    DispatchRaysIndex,      // SV_DispatchRaysIndex uint3
    DispatchRaysDimensions, // SV_DispatchRaysDimensions uint3
}

impl SvKind {
    /// HLSL semantic name.
    pub(super) const fn semantic(self) -> &'static str {
        match self {
            Self::DispatchThreadId => "SV_DispatchThreadID",
            Self::GroupThreadId => "SV_GroupThreadID",
            Self::GroupId => "SV_GroupID",
            Self::VertexId => "SV_VertexID",
            Self::InstanceId => "SV_InstanceID",
            Self::IsFrontFace => "SV_IsFrontFace",
            Self::DispatchRaysIndex => "SV_DispatchRaysIndex",
            Self::DispatchRaysDimensions => "SV_DispatchRaysDimensions",
        }
    }

    /// Slang ray-dispatch builtins are functions, not DXIL parameter semantics.
    pub(super) const fn ngpu_intrinsic(self) -> Option<&'static str> {
        match self {
            Self::DispatchRaysIndex => Some("ngpu_dispatch_rays_index()"),
            Self::DispatchRaysDimensions => Some("ngpu_dispatch_rays_dimensions()"),
            _ => None,
        }
    }

    /// The primitive type for the generated SV parameter.
    pub(super) const fn primitive(self) -> &'static str {
        match self {
            Self::DispatchThreadId
            | Self::GroupThreadId
            | Self::GroupId
            | Self::DispatchRaysIndex
            | Self::DispatchRaysDimensions => "uint3",
            Self::VertexId | Self::InstanceId => "uint",
            Self::IsFrontFace => "bool",
        }
    }
}

/// A single parameter from a `[ngpu_*]` entry-point signature.
#[derive(Debug, Clone)]
pub struct Param {
    /// Parameter name as written in the user source (e.g., `"data"`, `"id"`).
    pub name: String,
    /// Full type string as written (e.g., `"Scattered<uint>"`, `"ThreadId"`).
    pub ty: String,
    /// Classified kind.
    pub kind: ParamKind,
    /// `in` / `out` / `inout` qualifier, when present (mesh `out vertices` / `in payload`).
    pub qualifier: String,
    /// Array declarator on the name, e.g. `"[3]"` in `verts[3]`.
    pub array_suffix: String,
}

/// A parameter item in a `[ngpu_*]` entry-point signature.
///
/// Parameters may be wrapped in preprocessor conditionals (`#ifdef`/`#else`/`#endif`)
/// directly inside the function's parameter list (as in `fine.slang`'s MSAA variants).
/// This enum represents both the simple and conditional cases.
#[derive(Debug, Clone)]
pub enum ParamItem {
    Single(Param),
    /// A `#ifdef condition … #else … #endif` block directly inside the parameter list.
    Conditional {
        condition: String,
        then_params: Vec<Param>,
        else_params: Vec<Param>,
    },
}

// ---------------------------------------------------------------------------
// Entry definition
// ---------------------------------------------------------------------------

/// A fully parsed `[ngpu_*]` entry point.
#[derive(Debug, Clone)]
pub struct EntryDef {
    pub stage: Stage,
    pub fn_name: String,
    pub return_type: String,
    /// Return semantic (e.g., `"SV_Target"`) — fragment only.
    pub return_semantic: Option<String>,
    pub params: Vec<ParamItem>,
    /// `[numthreads(X, Y, Z)]` if present (compute / mesh / amplification).
    pub numthreads: Option<(u32, u32, u32)>,
    /// `[outputtopology("triangle")]` payload, if present (mesh).
    pub outputtopology: Option<String>,

    // Byte ranges in the *original* source for the apply_transforms step.
    /// The `[ngpu_*]` attribute span (including brackets).
    pub ngpu_attr_range: Range<usize>,
    /// The `[numthreads(...)]` span, if found adjacent to the entry.
    pub numthreads_attr_range: Option<Range<usize>>,
    /// The `[outputtopology(...)]` span, if found adjacent to the entry.
    pub outputtopology_attr_range: Option<Range<usize>>,
    /// The span of just the function name (e.g., `"cs_main"`).
    pub fn_name_range: Range<usize>,
    /// The `: SV_Target` span in the user function declaration (fragment only).
    pub return_semantic_range: Option<Range<usize>>,
}

// ---------------------------------------------------------------------------
// Finding entries
// ---------------------------------------------------------------------------

pub(super) const NGPU_STAGES: &[(&str, Stage)] = &[
    ("ngpu_compute", Stage::Compute),
    #[cfg(feature = "graphics")]
    ("ngpu_vertex", Stage::Vertex),
    #[cfg(feature = "graphics")]
    ("ngpu_fragment", Stage::Fragment),
    ("ngpu_raygen", Stage::RayGeneration),
    ("ngpu_miss", Stage::Miss),
    ("ngpu_closesthit", Stage::ClosestHit),
    ("ngpu_anyhit", Stage::AnyHit),
    ("ngpu_intersection", Stage::Intersection),
    ("ngpu_mesh", Stage::Mesh),
    ("ngpu_amplification", Stage::Amplification),
];

/// Find all `[ngpu_*]` entry points in `source`, sorted by position.
pub fn find_all_entries(source: &str) -> Vec<EntryDef> {
    let mut entries: Vec<EntryDef> = Vec::new();
    let bytes = source.as_bytes();
    let mut search_from = 0;

    loop {
        // Find the earliest [ngpu_*] from `search_from`.
        let mut found: Option<(usize, usize, Stage)> = None;
        for &(token, stage) in NGPU_STAGES {
            let needle = format!("[{token}]");
            if let Some(pos) = find_substr(source, search_from, &needle)
                && found.is_none_or(|(first, ..)| pos < first)
            {
                found = Some((pos, pos + needle.len(), stage));
            }
        }

        let Some((attr_start, attr_end, stage)) = found else {
            break;
        };

        // Skip if it's inside a line comment.
        if is_in_line_comment(source, attr_start) {
            search_from = attr_end;
            continue;
        }

        // Parse this entry.
        match parse_entry(source, attr_start, attr_end, stage, bytes) {
            Some(entry) => {
                search_from = entry.fn_name_range.end;
                entries.push(entry);
            }
            None => {
                search_from = attr_end;
            }
        }
    }

    entries
}

/// Parse a single entry, given the position of its `[ngpu_*]` attribute.
pub(super) fn parse_entry(
    source: &str,
    attr_start: usize,
    attr_end: usize,
    stage: Stage,
    _bytes: &[u8],
) -> Option<EntryDef> {
    // -----------------------------------------------------------------------
    // 1. Scan backward from attr_start to find the beginning of the attribute
    //    group (so we can find [numthreads] that appears BEFORE [ngpu_*]).
    // -----------------------------------------------------------------------
    let group_start = find_attr_group_start(source, attr_start);

    // -----------------------------------------------------------------------
    // 2. Scan forward from attr_end to collect remaining attributes and find
    //    the function declaration.
    // -----------------------------------------------------------------------
    let mut pos = attr_end;
    let mut numthreads_attr_range: Option<Range<usize>> = None;
    let mut numthreads: Option<(u32, u32, u32)> = None;
    let mut outputtopology_attr_range: Option<Range<usize>> = None;
    let mut outputtopology: Option<String> = None;

    // Scan forward through any attributes that follow [ngpu_*].
    loop {
        pos = skip_whitespace_and_comments(source, pos);
        if source.get(pos..)?.starts_with('[') {
            let (attr_content, bracket_end) = scan_bracket_block(source, pos)?;
            let trimmed = attr_content.trim();

            // Is it [numthreads(...)]?
            if trimmed.starts_with("numthreads")
                && let Some(nt) = parse_numthreads(trimmed)
            {
                numthreads = Some(nt);
                numthreads_attr_range = Some(pos..bracket_end);
            }
            if trimmed.starts_with("outputtopology")
                && let Some(topo) = parse_outputtopology(trimmed)
            {
                outputtopology = Some(topo);
                outputtopology_attr_range = Some(pos..bracket_end);
            }
            // Skip [shader("...")] — it will be replaced by our generated one.
            pos = bracket_end;
        } else {
            break;
        }
    }

    // Also check the backward group for [numthreads] if not found forward.
    if numthreads.is_none()
        && let Some((nt, nt_range)) = find_numthreads_in_range(source, group_start, attr_start)
    {
        numthreads = Some(nt);
        numthreads_attr_range = Some(nt_range);
    }
    if outputtopology.is_none()
        && let Some((topo, range)) = find_outputtopology_in_range(source, group_start, attr_start)
    {
        outputtopology = Some(topo);
        outputtopology_attr_range = Some(range);
    }

    // -----------------------------------------------------------------------
    // 3. Parse the function signature starting at `pos`.
    // -----------------------------------------------------------------------
    pos = skip_whitespace_and_comments(source, pos);

    // Return type: everything up to the function name.
    let (return_type, pos) = scan_identifier(source, pos)?;
    let pos = skip_whitespace_and_comments(source, pos);

    // Function name.
    let fn_name_start = pos;
    let (fn_name, pos) = scan_identifier(source, pos)?;
    let fn_name_end = pos;

    let pos = skip_whitespace_and_comments(source, pos);
    if !source.get(pos..)?.starts_with('(') {
        return None; // Not a function declaration
    }

    // Parameter list (balanced parens, handles nested angle brackets).
    let params_open = pos;
    let params_close = find_matching_close(source, params_open, '(', ')')?;
    let params_str = source.get(params_open + 1..params_close)?;
    let mut params = parse_params_items(params_str);
    reclassify_passthrough(&mut params, stage);

    let pos = params_close + 1;
    let pos = skip_whitespace_and_comments(source, pos);

    // Optional return semantic: `: SV_Target` etc.
    let (return_semantic, return_semantic_range) = if source.get(pos..)?.starts_with(':') {
        let colon_pos = pos;
        let pos = skip_whitespace_and_comments(source, colon_pos + 1);
        let (semantic, end_pos) =
            scan_identifier(source, pos).unwrap_or_else(|| (String::new(), pos));
        if semantic.is_empty() {
            (None, None)
        } else {
            let sem_range = colon_pos..end_pos;
            (Some(semantic), Some(sem_range))
        }
    } else {
        (None, None)
    };

    Some(EntryDef {
        stage,
        fn_name,
        return_type,
        return_semantic,
        params,
        numthreads,
        outputtopology,
        ngpu_attr_range: attr_start..attr_end,
        numthreads_attr_range,
        outputtopology_attr_range,
        fn_name_range: fn_name_start..fn_name_end,
        return_semantic_range,
    })
}
