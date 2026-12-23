const std = @import("std");
const llm = @import("llm");
const McpToolSet = @import("McpToolSet.zig");
const Tool = @import("Tool.zig");

const Allocator = std.mem.Allocator;

/// Describes the host system environment scope for a session.
pub const SystemEnvironment = struct {
    /// Working directory for the session (must be an absolute path if provided).
    cwd: ?[]const u8 = null,
    /// Additional workspace root directories expanding the session's filesystem scope.
    additional_directories: []const []const u8 = &.{},
    /// Directory for session-scoped temporary files (must be an absolute path if provided).
    /// When null (or invalid), `SessionState.init` resolves a platform default from `environ_map`
    /// (`TMPDIR` -> `/tmp` on POSIX; `TEMP`/`TMP`/`USERPROFILE`/`SystemRoot` -> `C:\Windows\Temp` on Windows).
    /// Guaranteed to be non-null (and a non-empty absolute path) once stored in `SessionState`.
    temp_dir: ?[]const u8 = null,
    /// Immutable host process environment variables (e.g. `init.environ_map`).
    /// Deep-copied into `SessionState`'s arena on `SessionState.init`.
    /// Follows `std.process.RunOptions.environ_map` semantics: `null` inherits the host process
    /// environment, whereas a non-null empty `Environ.Map` gives child processes an empty environment
    /// (with `argv[0]` resolution still using the parent `PATH`).
    environ_map: ?*const std.process.Environ.Map = null,
};

/// An environment variable override for an MCP server subprocess.
pub const McpEnvVar = struct {
    name: []const u8,
    value: []const u8,
};

/// A custom HTTP header sent when connecting to an HTTP MCP server.
pub const McpHttpHeader = struct {
    name: []const u8,
    value: []const u8,
};

/// Transport-tagged configuration for an MCP server attached to a `Session`.
pub const McpServerConfig = union(enum) {
    stdio: Stdio,
    http: Http,

    pub const Stdio = struct {
        /// Human-readable server name (used for tool name prefixing and logging).
        name: []const u8,
        /// Executable name or path to spawn.
        command: []const u8,
        /// Command-line arguments passed to the executable.
        args: []const []const u8 = &.{},
        /// Per-server environment variable overrides applied on top of the filtered base environment.
        env: []const McpEnvVar = &.{},
        /// Optional working directory override. When `null`, inherits `SessionConfig.system_environment.cwd`.
        cwd: ?[]const u8 = null,
        /// Stderr handling for the subprocess.
        stderr: std.process.SpawnOptions.StdIo = .inherit,
    };

    pub const Http = struct {
        /// Human-readable server name (used for tool name prefixing and logging).
        name: []const u8,
        /// Target MCP Streamable HTTP endpoint URL (`http://` or `https://`).
        url: []const u8,
        /// Optional custom HTTP headers (e.g. `Authorization`) sent with requests.
        headers: []const McpHttpHeader = &.{},
    };
};

/// Session-level options controlling MCP tool naming and client behavior.
pub const McpOptions = struct {
    naming_policy: McpToolSet.NamingPolicy = .prefix_server,
    init_timeout_ms: ?u64 = 30_000,
    list_timeout_ms: ?u64 = 30_000,
    call_timeout_ms: ?u64 = 60_000,
    max_list_tools_pages: usize = 100,
    /// Optional shared HTTP client borrowed by HTTP MCP transports (must outlive the `Session`).
    /// When `null`, each `HttpTransport` creates and owns its own `std.http.Client`.
    http_client: ?*std.http.Client = null,
};

/// Configuration for initializing a Session.
///
/// All value and string data (`model`, `system_prompt`, `system_environment`,
/// `mcp_servers`, and the `tools` pointer slice container itself) is consumed or
/// deep-copied by `Session.init` and need not outlive the `init` call. Only the
/// `*const Tool` instances referenced by `tools` (and their descriptor metadata)
/// are borrowed and must outlive the `Session`.
pub const SessionConfig = struct {
    /// The LLM model to be used by the Session (strings are deep-copied by `Session.init`).
    model: llm.types.Model,
    /// Executable tools available to the Session. The slice itself is copied by `Session.init`;
    /// each pointed-to `Tool` instance (and its descriptor) must outlive the `Session`.
    tools: []const *const Tool = &.{},
    /// MCP servers to spawn and attach to the Session for its lifetime.
    /// Their exposed tools are merged after `tools` and owned by the `Session`.
    mcp_servers: []const McpServerConfig = &.{},
    /// Options controlling MCP tool naming and client request behavior.
    mcp_options: McpOptions = .{},
    /// Optional system prompt for the Session (deep-copied by `Session.init`).
    system_prompt: ?[]const u8 = null,
    /// Host system environment configuration (deep-copied by `Session.init`).
    system_environment: SystemEnvironment = .{},
};

/// Represents the input to start a single execution turn in a Session.
pub const Turn = struct {
    /// The input text prompt or message for this turn.
    prompt: []const u8,
};

/// The result of an intermediate step executed during a turn.
///
/// Passive data type: all slices live in the caller-provided turn `arena`.
pub const IntermediateStepResult = union(enum) {
    /// The result of an LLM generation step.
    step_result: llm.types.StepResult,
    /// The result of executing a tool call requested by the model.
    tool_result: llm.types.ToolResult,
};

/// The final result of a turn, including all intermediate steps taken and the final LLM step result.
///
/// Passive data type: all slices and nested step/tool results live in the caller-provided
/// `arena` passed to `Session.executeTurn` / `executeTurnStreaming`.
pub const TurnResult = struct {
    /// The history of intermediate steps (model thoughts, tool calls, and results) executed during the turn.
    intermediate_steps: []const IntermediateStepResult,
    /// The final step result that completed the turn (typically the model's final text output).
    final_step: llm.types.StepResult,
};

/// The data chunk representing incremental updates in a streaming Agent turn.
pub const StreamingChunk = union(enum) {
    /// An incremental update chunk from the streaming LLM response.
    /// Slices inside `model_chunk` are transient and valid only for the duration of the callback.
    model_chunk: llm.types.StreamingChunk,
    /// The outcome/result of executing a tool.
    /// Slices inside `tool_result` borrow from the caller-provided turn `arena` passed to
    /// `Session.executeTurnStreaming` and remain valid until that arena is reset or deinited.
    tool_result: llm.types.ToolResult,
};

/// Callback function signature for processing streaming response chunks.
pub const StreamingCallback = *const fn (context: ?*anyopaque, chunk: StreamingChunk) void;
