const std = @import("std");
const llm = @import("llm");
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

/// Configuration for initializing a Session.
///
/// All value and string data (`model`, `system_prompt`, `system_environment`, and the
/// `tools` pointer slice container itself) is deep-copied by `Session.init` and need
/// not outlive the `init` call. Only the `*const Tool` instances referenced by `tools`
/// (and their descriptor metadata) are borrowed and must outlive the `Session`.
pub const SessionConfig = struct {
    /// The LLM model to be used by the Session (strings are deep-copied by `Session.init`).
    model: llm.types.Model,
    /// Executable tools available to the Session. The slice itself is copied by `Session.init`;
    /// each pointed-to `Tool` instance (and its descriptor) must outlive the `Session`.
    tools: []const *const Tool = &.{},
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
/// An intermediate step is either a response from the model that required further
/// processing (e.g. a tool call) or the result of executing a tool call requested by
/// the model.
pub const IntermediateStepResult = union(enum) {
    /// The result of an LLM generation step.
    step_result: *llm.types.StepResult,
    /// The result of executing a tool call requested by the model.
    tool_result: llm.types.OwnedToolResult,

    /// Frees the resources associated with the intermediate step result.
    pub fn deinit(self: *IntermediateStepResult) void {
        switch (self.*) {
            .step_result => |step_result| step_result.deinit(),
            .tool_result => |*tool_result| tool_result.deinit(),
        }
        self.* = undefined;
    }
};

/// The final result of a turn, including all intermediate steps taken and the final LLM step result.
/// Memory must be freed using the `deinit` method.
pub const TurnResult = struct {
    /// The allocator used to allocate resources in this TurnResult.
    allocator: Allocator,
    /// The history of intermediate steps (model thoughts, tool calls, and results) executed during the turn.
    intermediate_steps: []IntermediateStepResult,
    /// The final step result that completed the turn (typically the model's final text output).
    final_step: *llm.types.StepResult,

    /// Deinitializes the TurnResult and frees all associated memory.
    ///
    /// This method must be called exactly once for each TurnResult when it is no longer needed.
    /// All `intermediate_steps` and `final_step` will be deinitialized in order to free their
    /// allocated resources.
    pub fn deinit(self: *TurnResult) void {
        for (self.intermediate_steps) |*step| {
            step.deinit();
        }
        self.final_step.deinit();
        self.allocator.free(self.intermediate_steps);
        self.* = undefined;
    }
};

/// The data chunk representing incremental updates in a streaming Agent turn.
pub const StreamingChunk = union(enum) {
    /// An incremental update chunk from the streaming LLM response.
    model_chunk: llm.types.StreamingChunk,
    /// The outcome/result of executing a tool.
    tool_result: llm.types.ToolResult,
};

/// Callback function signature for processing streaming response chunks.
pub const StreamingCallback = *const fn (context: ?*anyopaque, chunk: StreamingChunk) void;
