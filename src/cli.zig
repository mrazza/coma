//! CLI argument parsing, `.env` loading, configuration resolution, model matching,
//! and interactive REPL slash-command parsing for the COMA binary.

const std = @import("std");
const build_options = @import("build_options");
const agent = @import("agent");
const llm = @import("llm");

const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Semantic version of COMA, sourced from `build.zig.zon`.
pub const version: []const u8 = build_options.version;

/// Default general-purpose system prompt used when none is provided via CLI or environment.
pub const default_system_prompt: []const u8 =
    "You are COMA, a helpful AI assistant. Answer questions accurately and concisely, " ++
    "use your available tools carefully when needed to gather information or perform actions, " ++
    "and track multi-step tasks using your todo tool when available.";

/// Maximum allowed size of a `--system-prompt-file` or `.env` file (1 MiB).
pub const max_config_file_bytes: usize = 1024 * 1024;

/// Maximum allowed size of a single interactive REPL input line (1 MiB).
pub const max_repl_input_bytes: usize = 1024 * 1024;

/// Usage and help text printed by `--help` / `-h`.
pub const help_text: []const u8 = std.fmt.comptimePrint(
    \\COMA (Comptime Agent) v{s}
    \\
    \\Usage:
    \\  coma --model <id> [options]          Start an interactive chat session
    \\  coma --acp --model <id> [options]    Run as an ACP JSON-RPC server over stdio
    \\  coma --list-models                   List available models and exit
    \\
    \\Options:
    \\  -m, --model <id>                 Model ID or display name (required for chat/ACP)
    \\      --acp                        Run as an ACP server over stdio (alias: `acp`)
    \\      --list-models                List available models from the provider and exit
    \\      --system-prompt <text>       Override the default system prompt inline
    \\      --system-prompt-file <path>  Override the default system prompt from a file
    \\      --shell <choice>             Shell tool: default, sh, bash, zsh, cmd,
    \\                                   powershell, pwsh, none (default: default)
    \\      --no-todo                    Disable the built-in write_todo tool
    \\  -V, --version                    Print version and exit
    \\  -h, --help                       Show this help message and exit
    \\
    \\Environment Variables (also read from .env in current directory as fallback):
    \\  GEMINI_API_KEY                   Google Gemini API key (or GOOGLE_API_KEY)
    \\  COMA_MODEL                       Default value for --model
    \\  COMA_SYSTEM_PROMPT               Default value for --system-prompt
    \\  COMA_SYSTEM_PROMPT_FILE          Default value for --system-prompt-file
    \\  COMA_SHELL                       Default value for --shell
    \\  COMA_NO_TODO                     Disable write_todo when set to 1/true/yes
    \\
    \\Precedence: CLI flag > environment variable > .env file > built-in default.
    \\
, .{version});

/// Interactive REPL slash-command help text.
pub const repl_help_text: []const u8 =
    \\Interactive commands:
    \\  /help           Show this help message
    \\  /exit, /quit    Exit the chat session (or press Ctrl+D)
    \\
;

/// Operating mode selected by CLI flags.
pub const Mode = enum {
    chat,
    acp,
    list_models,
    help,
    version,
};

/// Built-in shell tool selection.
pub const ShellChoice = enum {
    default,
    sh,
    bash,
    zsh,
    cmd,
    powershell,
    pwsh,
    none,

    pub fn parse(raw: []const u8) ?ShellChoice {
        inline for (@typeInfo(ShellChoice).@"enum".field_names) |field_name| {
            if (std.ascii.eqlIgnoreCase(raw, field_name)) {
                return @field(ShellChoice, field_name);
            }
        }
        return null;
    }

    pub fn toTool(self: ShellChoice) ?*const agent.Tool {
        return switch (self) {
            .default => &agent.Tool.BuiltIn.Shell.default,
            .sh => &agent.Tool.BuiltIn.Shell.sh,
            .bash => &agent.Tool.BuiltIn.Shell.bash,
            .zsh => &agent.Tool.BuiltIn.Shell.zsh,
            .cmd => &agent.Tool.BuiltIn.Shell.cmd,
            .powershell => &agent.Tool.BuiltIn.Shell.powershell,
            .pwsh => &agent.Tool.BuiltIn.Shell.pwsh,
            .none => null,
        };
    }
};

/// Parsed `.env` key-value store backed by an internal arena allocator.
pub const DotEnv = struct {
    arena: std.heap.ArenaAllocator,
    entries: std.StringHashMapUnmanaged([]const u8),

    pub fn initEmpty(allocator: Allocator) DotEnv {
        return .{
            .arena = std.heap.ArenaAllocator.init(allocator),
            .entries = .empty,
        };
    }

    pub fn deinit(self: *DotEnv) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const DotEnv, key: []const u8) ?[]const u8 {
        return self.entries.get(key);
    }

    /// Parses `.env`-formatted text into key-value pairs.
    ///
    /// Supports `#` comments, blank lines, optional leading `export `, whitespace trimming,
    /// matching single or double quotes around values, and last-wins duplicate keys.
    pub fn parse(allocator: Allocator, content: []const u8) Allocator.Error!DotEnv {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        var entries: std.StringHashMapUnmanaged([]const u8) = .empty;

        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw_line| {
            const trimmed = std.mem.trim(u8, raw_line, " \t\r");
            if (trimmed.len == 0 or trimmed[0] == '#') continue;

            const without_export = if (std.mem.startsWith(u8, trimmed, "export ") or std.mem.startsWith(u8, trimmed, "export\t"))
                std.mem.trimStart(u8, trimmed["export".len..], " \t")
            else
                trimmed;

            const eq_idx = std.mem.indexOfScalar(u8, without_export, '=') orelse continue;
            const key = std.mem.trim(u8, without_export[0..eq_idx], " \t");
            if (key.len == 0) continue;

            var val = std.mem.trim(u8, without_export[eq_idx + 1 ..], " \t");
            if (val.len >= 2 and ((val[0] == '"' and val[val.len - 1] == '"') or (val[0] == '\'' and val[val.len - 1] == '\''))) {
                val = val[1 .. val.len - 1];
            }

            const owned_key = try a.dupe(u8, key);
            const owned_val = try a.dupe(u8, val);
            try entries.put(a, owned_key, owned_val);
        }

        return .{
            .arena = arena,
            .entries = entries,
        };
    }

    /// Loads and parses `filename` from `dir`. Returns an empty `DotEnv` if the file does not exist.
    pub fn loadFromDir(allocator: Allocator, io: Io, dir: std.Io.Dir, filename: []const u8) !DotEnv {
        const file = dir.openFile(io, filename, .{ .mode = .read_only }) catch |err| switch (err) {
            error.FileNotFound => return initEmpty(allocator),
            else => return err,
        };
        defer file.close(io);

        const content = try readFileAll(allocator, io, file, max_config_file_bytes);
        defer allocator.free(content);

        return try parse(allocator, content);
    }
};

/// Resolved runtime configuration for the COMA CLI binary.
pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    mode: Mode,
    model: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
    system_prompt: []const u8 = default_system_prompt,
    shell: ShellChoice = .default,
    enable_todo: bool = true,

    pub fn deinit(self: *Config) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Populates `buf` with the enabled built-in tools and returns the active slice.
    pub fn collectTools(self: *const Config, buf: *[2]*const agent.Tool) []const *const agent.Tool {
        var count: usize = 0;
        if (self.enable_todo) {
            buf[count] = &agent.Tool.BuiltIn.Todo;
            count += 1;
        }
        if (self.shell.toTool()) |shell_tool| {
            buf[count] = shell_tool;
            count += 1;
        }
        return buf[0..count];
    }
};

/// Human-readable CLI configuration or validation error.
pub const ErrorInfo = struct {
    arena: std.heap.ArenaAllocator,
    message: []const u8,

    pub fn deinit(self: *ErrorInfo) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Outcome of loading and validating CLI + environment configuration.
pub const LoadOutcome = union(enum) {
    ok: Config,
    err: ErrorInfo,

    pub fn deinit(self: *LoadOutcome) void {
        switch (self.*) {
            .ok => |*cfg| cfg.deinit(),
            .err => |*e| e.deinit(),
        }
    }
};

fn makeError(allocator: Allocator, comptime fmt: []const u8, args: anytype) Allocator.Error!LoadOutcome {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const msg = try std.fmt.allocPrint(arena.allocator(), fmt, args);
    return .{ .err = .{ .arena = arena, .message = msg } };
}

fn readFileAll(allocator: Allocator, io: Io, file: std.Io.File, max_bytes: usize) ![]u8 {
    var read_buf: [4096]u8 = undefined;
    var reader = file.reader(io, &read_buf);
    return try reader.interface.allocRemaining(allocator, .limited(max_bytes));
}

fn readFilePathAlloc(allocator: Allocator, io: Io, path: []const u8, max_bytes: usize) ![]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only })
    else
        try std.Io.Dir.openFile(.cwd(), io, path, .{ .mode = .read_only });
    defer file.close(io);
    return try readFileAll(allocator, io, file, max_bytes);
}

fn lookupMapNonEmpty(
    environ_map: ?*const std.process.Environ.Map,
    key: []const u8,
) ?[]const u8 {
    const map = environ_map orelse return null;
    const val = map.get(key) orelse return null;
    return if (val.len > 0) val else null;
}

fn lookupDotEnvNonEmpty(
    dotenv: *const DotEnv,
    key: []const u8,
) ?[]const u8 {
    const val = dotenv.get(key) orelse return null;
    return if (val.len > 0) val else null;
}

fn lookupNonEmpty(
    environ_map: ?*const std.process.Environ.Map,
    dotenv: *const DotEnv,
    key: []const u8,
) ?[]const u8 {
    return lookupMapNonEmpty(environ_map, key) orelse lookupDotEnvNonEmpty(dotenv, key);
}

fn parseBoolEnv(raw: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(raw, "1") or std.ascii.eqlIgnoreCase(raw, "true") or std.ascii.eqlIgnoreCase(raw, "yes")) {
        return true;
    }
    if (std.ascii.eqlIgnoreCase(raw, "0") or std.ascii.eqlIgnoreCase(raw, "false") or std.ascii.eqlIgnoreCase(raw, "no")) {
        return false;
    }
    return null;
}

const FlagValueResult = union(enum) {
    matched: []const u8,
    missing_value,
    not_matched,
};

fn matchValueFlag(
    cli_args: []const []const u8,
    index: *usize,
    long_name: []const u8,
    short_name: ?[]const u8,
) FlagValueResult {
    const arg = cli_args[index.*];

    if (std.mem.eql(u8, arg, long_name) or (short_name != null and std.mem.eql(u8, arg, short_name.?))) {
        if (index.* + 1 >= cli_args.len) return .missing_value;
        index.* += 1;
        return .{ .matched = cli_args[index.*] };
    }

    if (std.mem.startsWith(u8, arg, long_name) and arg.len > long_name.len and arg[long_name.len] == '=') {
        return .{ .matched = arg[long_name.len + 1 ..] };
    }

    return .not_matched;
}

/// Parses `cli_args` (excluding `argv[0]`), merges environment variables and `.env` fallback
/// with precedence `CLI > process env > .env > default`, and validates all options.
pub fn loadConfig(
    allocator: Allocator,
    io: Io,
    cli_args: []const []const u8,
    environ_map: ?*const std.process.Environ.Map,
    dotenv: *const DotEnv,
) Allocator.Error!LoadOutcome {
    var show_help = false;
    var show_version = false;
    var run_acp = false;
    var list_models = false;
    var cli_model: ?[]const u8 = null;
    var cli_system_prompt: ?[]const u8 = null;
    var cli_system_prompt_file: ?[]const u8 = null;
    var cli_shell: ?[]const u8 = null;
    var cli_no_todo = false;

    var i: usize = 0;
    while (i < cli_args.len) : (i += 1) {
        const arg = cli_args[i];

        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            show_help = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "-V") or std.mem.eql(u8, arg, "--version")) {
            show_version = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--acp") or std.mem.eql(u8, arg, "acp")) {
            run_acp = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--list-models")) {
            list_models = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--no-todo")) {
            cli_no_todo = true;
            continue;
        }

        switch (matchValueFlag(cli_args, &i, "--model", "-m")) {
            .matched => |v| {
                cli_model = v;
                continue;
            },
            .missing_value => return makeError(allocator, "Option '{s}' requires a value.", .{arg}),
            .not_matched => {},
        }

        switch (matchValueFlag(cli_args, &i, "--system-prompt", null)) {
            .matched => |v| {
                cli_system_prompt = v;
                continue;
            },
            .missing_value => return makeError(allocator, "Option '--system-prompt' requires a value.", .{}),
            .not_matched => {},
        }

        switch (matchValueFlag(cli_args, &i, "--system-prompt-file", null)) {
            .matched => |v| {
                cli_system_prompt_file = v;
                continue;
            },
            .missing_value => return makeError(allocator, "Option '--system-prompt-file' requires a value.", .{}),
            .not_matched => {},
        }

        switch (matchValueFlag(cli_args, &i, "--shell", null)) {
            .matched => |v| {
                cli_shell = v;
                continue;
            },
            .missing_value => return makeError(allocator, "Option '--shell' requires a value.", .{}),
            .not_matched => {},
        }

        if (std.mem.startsWith(u8, arg, "-")) {
            return makeError(allocator, "Unknown option: '{s}'. Run with --help for usage.", .{arg});
        }
        return makeError(allocator, "Unexpected argument: '{s}'. Run with --help for usage.", .{arg});
    }

    if (show_help) {
        return .{ .ok = .{ .arena = std.heap.ArenaAllocator.init(allocator), .mode = .help } };
    }
    if (show_version) {
        return .{ .ok = .{ .arena = std.heap.ArenaAllocator.init(allocator), .mode = .version } };
    }

    if (run_acp and list_models) {
        return makeError(allocator, "Cannot combine --acp and --list-models.", .{});
    }

    const mode: Mode = if (list_models) .list_models else if (run_acp) .acp else .chat;

    // Resolve API key (required for list_models, chat, and acp).
    // Check process environment first for both variable names before falling back to .env.
    const raw_api_key = lookupMapNonEmpty(environ_map, "GEMINI_API_KEY") orelse
        lookupMapNonEmpty(environ_map, "GOOGLE_API_KEY") orelse
        lookupDotEnvNonEmpty(dotenv, "GEMINI_API_KEY") orelse
        lookupDotEnvNonEmpty(dotenv, "GOOGLE_API_KEY") orelse
        return makeError(allocator, "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in the environment or .env file.", .{});

    var arena = std.heap.ArenaAllocator.init(allocator);
    var arena_transferred = false;
    defer if (!arena_transferred) arena.deinit();
    const a = arena.allocator();

    const api_key = try a.dupe(u8, raw_api_key);

    if (mode == .list_models) {
        arena_transferred = true;
        return .{ .ok = .{
            .arena = arena,
            .mode = .list_models,
            .api_key = api_key,
        } };
    }

    // Resolve model (required for chat and acp).
    const raw_model = blk: {
        if (cli_model) |m| {
            if (m.len == 0) {
                return makeError(allocator, "Option '--model' cannot be empty.", .{});
            }
            break :blk m;
        }
        break :blk lookupNonEmpty(environ_map, dotenv, "COMA_MODEL") orelse {
            return makeError(
                allocator,
                "No model specified. Pass --model <id> or set COMA_MODEL (use --list-models to see available models).",
                .{},
            );
        };
    };
    const model = try a.dupe(u8, raw_model);

    // Resolve shell tool.
    const raw_shell = cli_shell orelse lookupNonEmpty(environ_map, dotenv, "COMA_SHELL") orelse "default";
    const shell = ShellChoice.parse(raw_shell) orelse {
        return makeError(
            allocator,
            "Invalid shell '{s}'. Expected one of: default, sh, bash, zsh, cmd, powershell, pwsh, none.",
            .{raw_shell},
        );
    };

    // Resolve todo toggle.
    var enable_todo = true;
    if (cli_no_todo) {
        enable_todo = false;
    } else if (lookupNonEmpty(environ_map, dotenv, "COMA_NO_TODO")) |raw_no_todo| {
        const parsed_bool = parseBoolEnv(raw_no_todo) orelse {
            return makeError(
                allocator,
                "Invalid boolean value for COMA_NO_TODO: '{s}'. Expected 1/true/yes or 0/false/no.",
                .{raw_no_todo},
            );
        };
        enable_todo = !parsed_bool;
    }

    // Resolve system prompt (replace-only override; precedence: CLI > process env > .env > default).
    if (cli_system_prompt != null and cli_system_prompt_file != null) {
        return makeError(allocator, "Cannot specify both --system-prompt and --system-prompt-file.", .{});
    }

    const system_prompt: []const u8 = if (cli_system_prompt) |inline_sp|
        try a.dupe(u8, inline_sp)
    else if (cli_system_prompt_file) |sp_path|
        readFilePathAlloc(a, io, sp_path, max_config_file_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return makeError(allocator, "Failed to read system prompt file '{s}': {s}", .{ sp_path, @errorName(err) }),
        }
    else blk: {
        const env_inline = lookupMapNonEmpty(environ_map, "COMA_SYSTEM_PROMPT");
        const env_file = lookupMapNonEmpty(environ_map, "COMA_SYSTEM_PROMPT_FILE");
        if (env_inline != null and env_file != null) {
            return makeError(allocator, "Cannot set both COMA_SYSTEM_PROMPT and COMA_SYSTEM_PROMPT_FILE.", .{});
        }
        if (env_inline) |sp| break :blk try a.dupe(u8, sp);
        if (env_file) |sp_path| {
            break :blk readFilePathAlloc(a, io, sp_path, max_config_file_bytes) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return makeError(allocator, "Failed to read system prompt file '{s}': {s}", .{ sp_path, @errorName(err) }),
            };
        }

        const dot_inline = lookupDotEnvNonEmpty(dotenv, "COMA_SYSTEM_PROMPT");
        const dot_file = lookupDotEnvNonEmpty(dotenv, "COMA_SYSTEM_PROMPT_FILE");
        if (dot_inline != null and dot_file != null) {
            return makeError(allocator, "Cannot set both COMA_SYSTEM_PROMPT and COMA_SYSTEM_PROMPT_FILE in .env.", .{});
        }
        if (dot_inline) |sp| break :blk try a.dupe(u8, sp);
        if (dot_file) |sp_path| {
            break :blk readFilePathAlloc(a, io, sp_path, max_config_file_bytes) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return makeError(allocator, "Failed to read system prompt file '{s}': {s}", .{ sp_path, @errorName(err) }),
            };
        }
        break :blk default_system_prompt;
    };

    arena_transferred = true;
    return .{ .ok = .{
        .arena = arena,
        .mode = mode,
        .model = model,
        .api_key = api_key,
        .system_prompt = system_prompt,
        .shell = shell,
        .enable_todo = enable_todo,
    } };
}

/// Resolves a user-supplied model query against a list of provider models.
///
/// Match priority:
/// 1. Exact match on `model.id` (e.g. `models/gemini-2.5-flash`)
/// 2. Exact match on `model.id` with `"models/"` prefix stripped (e.g. `gemini-2.5-flash`)
/// 3. Exact match on `model.display_name`
/// 4. Unambiguous case-insensitive match on `model.id`, stripped `model.id`, or `model.display_name`
///
/// Returned strings are allocated with `allocator`; caller owns both `id` and `display_name`.
pub fn resolveModel(
    allocator: Allocator,
    models: []const llm.types.Model,
    query: []const u8,
) Allocator.Error!?llm.types.Model {
    // 1. Exact ID match
    for (models) |m| {
        if (std.mem.eql(u8, m.id, query)) return try dupeModel(allocator, m);
    }

    // 2. Exact ID match ignoring leading "models/"
    for (models) |m| {
        if (stripModelsPrefix(m.id)) |bare| {
            if (std.mem.eql(u8, bare, query)) return try dupeModel(allocator, m);
        }
    }

    // 3. Exact display name match
    for (models) |m| {
        if (std.mem.eql(u8, m.display_name, query)) return try dupeModel(allocator, m);
    }

    // 4. Unambiguous case-insensitive match
    var ci_match: ?llm.types.Model = null;
    for (models) |m| {
        const bare = stripModelsPrefix(m.id) orelse m.id;
        if (std.ascii.eqlIgnoreCase(m.id, query) or
            std.ascii.eqlIgnoreCase(bare, query) or
            std.ascii.eqlIgnoreCase(m.display_name, query))
        {
            if (ci_match != null) return null; // Ambiguous
            ci_match = m;
        }
    }

    if (ci_match) |m| return try dupeModel(allocator, m);
    return null;
}

fn stripModelsPrefix(id: []const u8) ?[]const u8 {
    const prefix = "models/";
    if (std.mem.startsWith(u8, id, prefix)) return id[prefix.len..];
    return null;
}

fn dupeModel(allocator: Allocator, m: llm.types.Model) Allocator.Error!llm.types.Model {
    const id = try allocator.dupe(u8, m.id);
    errdefer allocator.free(id);
    const display_name = try allocator.dupe(u8, m.display_name);
    return .{ .id = id, .display_name = display_name };
}

/// Interactive REPL slash command parsed from a user input line.
pub const SlashCommand = union(enum) {
    none,
    help,
    exit,
    unknown: []const u8,
};

/// Parses a user input line for interactive REPL slash commands.
///
/// Treats lines starting with a Unix-like path containing another `/` in the first token
/// (e.g. `/etc/hosts`) as regular prompts rather than unknown slash commands.
pub fn parseSlashCommand(input: []const u8) SlashCommand {
    const trimmed = std.mem.trim(u8, input, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '/') return .none;

    var tokens = std.mem.tokenizeAny(u8, trimmed, " \t");
    const cmd = tokens.next() orelse return .none;
    if (std.mem.indexOfScalar(u8, cmd[1..], '/') != null) return .none;

    if (std.ascii.eqlIgnoreCase(cmd, "/help") or std.mem.eql(u8, cmd, "/?")) {
        return .help;
    }
    if (std.ascii.eqlIgnoreCase(cmd, "/exit") or std.ascii.eqlIgnoreCase(cmd, "/quit")) {
        return .exit;
    }
    return .{ .unknown = cmd };
}

/// Errors returned by `readLine`.
pub const ReadLineError = error{
    LineTooLong,
    ReadFailed,
    OutOfMemory,
};

/// Dynamically reads a single `\n`-terminated line from `reader` into an allocation backed by
/// `allocator`, up to `max_bytes` bytes (excluding the trailing `\n`).
///
/// Returns `null` on clean EOF before any bytes were read. If the line exceeds `max_bytes`,
/// drains the remainder of the line up to `\n` (or EOF) so subsequent reads remain aligned,
/// and returns `error.LineTooLong`.
pub fn readLine(allocator: Allocator, reader: *Io.Reader, max_bytes: usize) ReadLineError!?[]u8 {
    var line: std.ArrayList(u8) = .empty;
    errdefer line.deinit(allocator);

    var overflowed = false;
    var read_any = false;

    while (true) {
        const buf = reader.buffered();
        if (buf.len > 0) {
            read_any = true;
            if (std.mem.indexOfScalar(u8, buf, '\n')) |nl_idx| {
                if (overflowed or line.items.len +| nl_idx > max_bytes) {
                    reader.toss(nl_idx + 1);
                    return error.LineTooLong;
                }
                try line.appendSlice(allocator, buf[0..nl_idx]);
                reader.toss(nl_idx + 1);
                return try line.toOwnedSlice(allocator);
            }

            if (overflowed or line.items.len +| buf.len > max_bytes) {
                overflowed = true;
                line.clearRetainingCapacity();
                reader.toss(buf.len);
            } else {
                try line.appendSlice(allocator, buf);
                reader.toss(buf.len);
            }
        }

        reader.fillMore() catch |err| switch (err) {
            error.EndOfStream => {
                if (overflowed) return error.LineTooLong;
                if (!read_any) return null;
                return try line.toOwnedSlice(allocator);
            },
            error.ReadFailed => return error.ReadFailed,
        };
    }
}

// ============================================================================
// Tests
// ============================================================================

test "DotEnv.parse handles comments, quotes, export, whitespace, and overwrites" {
    const allocator = std.testing.allocator;
    const raw =
        \\# A comment
        \\
        \\  GEMINI_API_KEY = "key-one"
        \\export COMA_MODEL='gemini-2.5-flash'
        \\COMA_SHELL=bash
        \\GEMINI_API_KEY="key-two"
        \\INVALID_LINE_WITHOUT_EQUALS
        \\=empty_key
        \\COMA_SYSTEM_PROMPT=Be concise
    ;

    var dotenv = try DotEnv.parse(allocator, raw);
    defer dotenv.deinit();

    try std.testing.expectEqualStrings("key-two", dotenv.get("GEMINI_API_KEY").?);
    try std.testing.expectEqualStrings("gemini-2.5-flash", dotenv.get("COMA_MODEL").?);
    try std.testing.expectEqualStrings("bash", dotenv.get("COMA_SHELL").?);
    try std.testing.expectEqualStrings("Be concise", dotenv.get("COMA_SYSTEM_PROMPT").?);
    try std.testing.expectEqual(@as(?[]const u8, null), dotenv.get("MISSING"));
}

test "DotEnv.loadFromDir returns empty map when file is missing and reads when present" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Missing file -> empty DotEnv
    {
        var dotenv = try DotEnv.loadFromDir(allocator, io, tmp.dir, ".env");
        defer dotenv.deinit();
        try std.testing.expectEqual(@as(?[]const u8, null), dotenv.get("GEMINI_API_KEY"));
    }

    // Present file
    {
        const f = try tmp.dir.createFile(io, ".env", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "GEMINI_API_KEY=abc123\nCOMA_MODEL=gemini-2.5-flash\n");

        var dotenv = try DotEnv.loadFromDir(allocator, io, tmp.dir, ".env");
        defer dotenv.deinit();
        try std.testing.expectEqualStrings("abc123", dotenv.get("GEMINI_API_KEY").?);
        try std.testing.expectEqualStrings("gemini-2.5-flash", dotenv.get("COMA_MODEL").?);
    }
}

test "loadConfig handles --help and --version without API key or model" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var dotenv = DotEnv.initEmpty(allocator);
    defer dotenv.deinit();

    for ([_][]const u8{ "-h", "--help" }) |flag| {
        var res = try loadConfig(allocator, io, &.{flag}, null, &dotenv);
        defer res.deinit();
        try std.testing.expectEqual(Mode.help, res.ok.mode);
    }

    for ([_][]const u8{ "-V", "--version" }) |flag| {
        var res = try loadConfig(allocator, io, &.{flag}, null, &dotenv);
        defer res.deinit();
        try std.testing.expectEqual(Mode.version, res.ok.mode);
    }
}

test "loadConfig handles --list-models without requiring --model" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=dot-key\n");
    defer dotenv.deinit();

    var res = try loadConfig(allocator, io, &.{"--list-models"}, null, &dotenv);
    defer res.deinit();

    try std.testing.expectEqual(Mode.list_models, res.ok.mode);
    try std.testing.expectEqualStrings("dot-key", res.ok.api_key.?);
    try std.testing.expectEqual(@as(?[]const u8, null), res.ok.model);
}

test "loadConfig enforces precedence: CLI > process env > .env > defaults" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var dotenv = try DotEnv.parse(allocator,
        \\GEMINI_API_KEY=dotenv-key
        \\COMA_MODEL=dotenv-model
        \\COMA_SHELL=sh
        \\COMA_SYSTEM_PROMPT=dotenv prompt
        \\COMA_NO_TODO=false
    );
    defer dotenv.deinit();

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    try env_map.put("GEMINI_API_KEY", "env-key");
    try env_map.put("COMA_MODEL", "env-model");
    try env_map.put("COMA_SHELL", "zsh");

    // 1. Process env beats .env; .env beats defaults
    {
        var res = try loadConfig(allocator, io, &.{}, &env_map, &dotenv);
        defer res.deinit();
        const cfg = res.ok;
        try std.testing.expectEqual(Mode.chat, cfg.mode);
        try std.testing.expectEqualStrings("env-key", cfg.api_key.?);
        try std.testing.expectEqualStrings("env-model", cfg.model.?);
        try std.testing.expectEqual(ShellChoice.zsh, cfg.shell);
        try std.testing.expectEqualStrings("dotenv prompt", cfg.system_prompt);
        try std.testing.expect(cfg.enable_todo);
    }

    // 2. CLI beats process env and .env
    {
        var res = try loadConfig(allocator, io, &.{
            "--acp",
            "-m",
            "cli-model",
            "--shell=bash",
            "--system-prompt=cli prompt",
            "--no-todo",
        }, &env_map, &dotenv);
        defer res.deinit();
        const cfg = res.ok;
        try std.testing.expectEqual(Mode.acp, cfg.mode);
        try std.testing.expectEqualStrings("cli-model", cfg.model.?);
        try std.testing.expectEqual(ShellChoice.bash, cfg.shell);
        try std.testing.expectEqualStrings("cli prompt", cfg.system_prompt);
        try std.testing.expect(!cfg.enable_todo);

        var tools_buf: [2]*const agent.Tool = undefined;
        const tools = cfg.collectTools(&tools_buf);
        try std.testing.expectEqual(@as(usize, 1), tools.len);
        try std.testing.expectEqualStrings("shell", tools[0].descriptor.name);
    }
}

test "loadConfig supports --system-prompt-file and COMA_SYSTEM_PROMPT_FILE" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        const f = try tmp.dir.createFile(io, "prompt.txt", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "Custom prompt from file.");
    }
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);
    const prompt_path = try std.fs.path.join(allocator, &.{ tmp_path, "prompt.txt" });
    defer allocator.free(prompt_path);

    var dotenv = try DotEnv.parse(allocator, "GOOGLE_API_KEY=g-key\nCOMA_MODEL=m1\n");
    defer dotenv.deinit();

    // Via CLI flag
    {
        var res = try loadConfig(allocator, io, &.{ "--system-prompt-file", prompt_path }, null, &dotenv);
        defer res.deinit();
        try std.testing.expectEqualStrings("Custom prompt from file.", res.ok.system_prompt);
    }

    // Via env var
    {
        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_SYSTEM_PROMPT_FILE", prompt_path);

        var res = try loadConfig(allocator, io, &.{}, &env_map, &dotenv);
        defer res.deinit();
        try std.testing.expectEqualStrings("Custom prompt from file.", res.ok.system_prompt);
    }

    // CLI --system-prompt overrides COMA_SYSTEM_PROMPT_FILE without conflict
    {
        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_SYSTEM_PROMPT_FILE", prompt_path);

        var res = try loadConfig(allocator, io, &.{ "--system-prompt", "Inline wins" }, &env_map, &dotenv);
        defer res.deinit();
        try std.testing.expectEqualStrings("Inline wins", res.ok.system_prompt);
    }
}

test "loadConfig reports validation errors cleanly" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var empty_dotenv = DotEnv.initEmpty(allocator);
    defer empty_dotenv.deinit();

    var key_dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=test-key\n");
    defer key_dotenv.deinit();

    var full_dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=test-key\nCOMA_MODEL=m1\n");
    defer full_dotenv.deinit();

    // Missing API key
    {
        var res = try loadConfig(allocator, io, &.{ "--model", "m1" }, null, &empty_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "GEMINI_API_KEY") != null);
    }

    // Missing model
    {
        var res = try loadConfig(allocator, io, &.{}, null, &key_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "--model") != null);
    }

    // Unknown flag
    {
        var res = try loadConfig(allocator, io, &.{"--bogus"}, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Unknown option") != null);
    }

    // Unexpected positional argument
    {
        var res = try loadConfig(allocator, io, &.{"hello"}, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Unexpected argument") != null);
    }

    // Missing value for --model
    {
        var res = try loadConfig(allocator, io, &.{"--model"}, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "requires a value") != null);
    }

    // Conflicting --acp and --list-models
    {
        var res = try loadConfig(allocator, io, &.{ "--acp", "--list-models" }, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Cannot combine") != null);
    }

    // Conflicting --system-prompt and --system-prompt-file
    {
        var res = try loadConfig(allocator, io, &.{ "--system-prompt", "a", "--system-prompt-file", "b" }, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Cannot specify both") != null);
    }

    // Conflicting env COMA_SYSTEM_PROMPT and COMA_SYSTEM_PROMPT_FILE
    {
        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_SYSTEM_PROMPT", "a");
        try env_map.put("COMA_SYSTEM_PROMPT_FILE", "b");

        var res = try loadConfig(allocator, io, &.{}, &env_map, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Cannot set both") != null);
    }

    // Invalid --shell
    {
        var res = try loadConfig(allocator, io, &.{ "--shell", "fish" }, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Invalid shell") != null);
    }

    // Invalid COMA_NO_TODO
    {
        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_NO_TODO", "maybe");

        var res = try loadConfig(allocator, io, &.{}, &env_map, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "COMA_NO_TODO") != null);
    }

    // Missing system prompt file
    {
        var res = try loadConfig(allocator, io, &.{ "--system-prompt-file", "/nonexistent/coma_prompt_file_98765.txt" }, null, &full_dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Failed to read system prompt file") != null);
    }
}

test "Config.collectTools respects shell and todo settings" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=k\nCOMA_MODEL=m\n");
    defer dotenv.deinit();

    // Default: Todo + Shell.default
    {
        var res = try loadConfig(allocator, io, &.{}, null, &dotenv);
        defer res.deinit();
        var buf: [2]*const agent.Tool = undefined;
        const tools = res.ok.collectTools(&buf);
        try std.testing.expectEqual(@as(usize, 2), tools.len);
        try std.testing.expectEqualStrings("write_todo", tools[0].descriptor.name);
        try std.testing.expectEqualStrings("shell", tools[1].descriptor.name);
    }

    // --shell none + --no-todo -> 0 tools
    {
        var res = try loadConfig(allocator, io, &.{ "--shell", "none", "--no-todo" }, null, &dotenv);
        defer res.deinit();
        var buf: [2]*const agent.Tool = undefined;
        const tools = res.ok.collectTools(&buf);
        try std.testing.expectEqual(@as(usize, 0), tools.len);
    }
}

test "resolveModel matches exact ID, bare ID, display name, and case-insensitive" {
    const allocator = std.testing.allocator;
    const models = [_]llm.types.Model{
        .{ .id = "models/gemini-2.5-flash", .display_name = "Gemini 2.5 Flash" },
        .{ .id = "models/gemini-2.5-pro", .display_name = "Gemini 2.5 Pro" },
    };

    // Exact ID
    {
        const m = (try resolveModel(allocator, &models, "models/gemini-2.5-flash")).?;
        defer {
            allocator.free(m.id);
            allocator.free(m.display_name);
        }
        try std.testing.expectEqualStrings("models/gemini-2.5-flash", m.id);
        try std.testing.expectEqualStrings("Gemini 2.5 Flash", m.display_name);
    }

    // Bare ID without models/ prefix
    {
        const m = (try resolveModel(allocator, &models, "gemini-2.5-pro")).?;
        defer {
            allocator.free(m.id);
            allocator.free(m.display_name);
        }
        try std.testing.expectEqualStrings("models/gemini-2.5-pro", m.id);
    }

    // Exact display name
    {
        const m = (try resolveModel(allocator, &models, "Gemini 2.5 Flash")).?;
        defer {
            allocator.free(m.id);
            allocator.free(m.display_name);
        }
        try std.testing.expectEqualStrings("models/gemini-2.5-flash", m.id);
    }

    // Case-insensitive display name
    {
        const m = (try resolveModel(allocator, &models, "gemini 2.5 pro")).?;
        defer {
            allocator.free(m.id);
            allocator.free(m.display_name);
        }
        try std.testing.expectEqualStrings("models/gemini-2.5-pro", m.id);
    }

    // Not found
    try std.testing.expectEqual(@as(?llm.types.Model, null), try resolveModel(allocator, &models, "nonexistent-model"));
}

test "parseSlashCommand distinguishes commands, unknown commands, and Unix paths" {
    try std.testing.expectEqual(SlashCommand.none, parseSlashCommand("hello world"));
    try std.testing.expectEqual(SlashCommand.none, parseSlashCommand(""));
    try std.testing.expectEqual(SlashCommand.none, parseSlashCommand("/"));
    try std.testing.expectEqual(SlashCommand.none, parseSlashCommand("/etc/hosts is a file"));
    try std.testing.expectEqual(SlashCommand.help, parseSlashCommand("/help"));
    try std.testing.expectEqual(SlashCommand.help, parseSlashCommand("  /HELP  "));
    try std.testing.expectEqual(SlashCommand.help, parseSlashCommand("/?"));
    try std.testing.expectEqual(SlashCommand.exit, parseSlashCommand("/exit"));
    try std.testing.expectEqual(SlashCommand.exit, parseSlashCommand("/quit"));

    switch (parseSlashCommand("/foo bar")) {
        .unknown => |cmd| try std.testing.expectEqualStrings("/foo", cmd),
        else => return error.TestUnexpectedResult,
    }
}

test "loadConfig resolves env layer before .env for system prompt and API key" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        const f = try tmp.dir.createFile(io, "env_prompt.txt", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "Prompt from env file.");
    }
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);
    const env_prompt_path = try std.fs.path.join(allocator, &.{ tmp_path, "env_prompt.txt" });
    defer allocator.free(env_prompt_path);

    // Process env COMA_SYSTEM_PROMPT overrides .env COMA_SYSTEM_PROMPT_FILE (even if .env file does not exist)
    {
        var dotenv = try DotEnv.parse(allocator,
            \\GEMINI_API_KEY=dotenv-gemini-key
            \\COMA_MODEL=m1
            \\COMA_SYSTEM_PROMPT_FILE=/nonexistent/should_not_be_read.txt
        );
        defer dotenv.deinit();

        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_SYSTEM_PROMPT", "Override from process env");
        try env_map.put("GOOGLE_API_KEY", "env-google-key");

        var res = try loadConfig(allocator, io, &.{}, &env_map, &dotenv);
        defer res.deinit();
        try std.testing.expect(res == .ok);
        try std.testing.expectEqualStrings("Override from process env", res.ok.system_prompt);
        // Process env GOOGLE_API_KEY also takes precedence over .env GEMINI_API_KEY
        try std.testing.expectEqualStrings("env-google-key", res.ok.api_key.?);
    }

    // Process env COMA_SYSTEM_PROMPT_FILE overrides .env COMA_SYSTEM_PROMPT
    {
        var dotenv = try DotEnv.parse(allocator,
            \\GEMINI_API_KEY=dotenv-key
            \\COMA_MODEL=m1
            \\COMA_SYSTEM_PROMPT=Dotenv inline prompt
        );
        defer dotenv.deinit();

        var env_map = std.process.Environ.Map.init(allocator);
        defer env_map.deinit();
        try env_map.put("COMA_SYSTEM_PROMPT_FILE", env_prompt_path);

        var res = try loadConfig(allocator, io, &.{}, &env_map, &dotenv);
        defer res.deinit();
        try std.testing.expect(res == .ok);
        try std.testing.expectEqualStrings("Prompt from env file.", res.ok.system_prompt);
    }

    // Both COMA_SYSTEM_PROMPT and COMA_SYSTEM_PROMPT_FILE inside .env still errors
    {
        var dotenv = try DotEnv.parse(allocator,
            \\GEMINI_API_KEY=dotenv-key
            \\COMA_MODEL=m1
            \\COMA_SYSTEM_PROMPT=inline
            \\COMA_SYSTEM_PROMPT_FILE=file.txt
        );
        defer dotenv.deinit();

        var res = try loadConfig(allocator, io, &.{}, null, &dotenv);
        defer res.deinit();
        try std.testing.expect(res == .err);
        try std.testing.expect(std.mem.indexOf(u8, res.err.message, "Cannot set both") != null);
    }
}

test "loadConfig handles OOM without leaks or double-free on both ok and err paths" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var key_only_dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=test-key\n");
    defer key_only_dotenv.deinit();

    var full_dotenv = try DotEnv.parse(allocator, "GEMINI_API_KEY=test-key\nCOMA_MODEL=m1\nCOMA_SYSTEM_PROMPT=hello\n");
    defer full_dotenv.deinit();

    const Cases = struct {
        fn runErrMissingModel(alloc: Allocator, test_io: Io, dotenv: *const DotEnv) !void {
            var res = try loadConfig(alloc, test_io, &.{}, null, dotenv);
            defer res.deinit();
            try std.testing.expect(res == .err);
        }

        fn runErrInvalidShell(alloc: Allocator, test_io: Io, dotenv: *const DotEnv) !void {
            var res = try loadConfig(alloc, test_io, &.{ "--shell", "fish" }, null, dotenv);
            defer res.deinit();
            try std.testing.expect(res == .err);
        }

        fn runOk(alloc: Allocator, test_io: Io, dotenv: *const DotEnv) !void {
            var res = try loadConfig(alloc, test_io, &.{}, null, dotenv);
            defer res.deinit();
            try std.testing.expect(res == .ok);
        }
    };

    try std.testing.checkAllAllocationFailures(allocator, Cases.runErrMissingModel, .{ io, &key_only_dotenv });
    try std.testing.checkAllAllocationFailures(allocator, Cases.runErrInvalidShell, .{ io, &full_dotenv });
    try std.testing.checkAllAllocationFailures(allocator, Cases.runOk, .{ io, &full_dotenv });
}

test "readLine handles normal lines, long lines (>1 KiB), EOF without newline, and LineTooLong recovery" {
    const allocator = std.testing.allocator;

    // Normal lines + empty line + final line without trailing newline
    {
        var reader = Io.Reader.fixed("first\n\nlast without newline");
        const l1 = (try readLine(allocator, &reader, 1024)).?;
        defer allocator.free(l1);
        try std.testing.expectEqualStrings("first", l1);

        const l2 = (try readLine(allocator, &reader, 1024)).?;
        defer allocator.free(l2);
        try std.testing.expectEqualStrings("", l2);

        const l3 = (try readLine(allocator, &reader, 1024)).?;
        defer allocator.free(l3);
        try std.testing.expectEqualStrings("last without newline", l3);

        try std.testing.expectEqual(@as(?[]u8, null), try readLine(allocator, &reader, 1024));
    }

    // Long line > 1 KiB streamed through a tiny 32-byte reader buffer
    {
        const long_payload = try allocator.alloc(u8, 4096);
        defer allocator.free(long_payload);
        @memset(long_payload, 'a');

        const stream_data = try std.fmt.allocPrint(allocator, "{s}\nsecond\n", .{long_payload});
        defer allocator.free(stream_data);

        const ChunkedReader = struct {
            data: []const u8,
            pos: usize = 0,
            interface: Io.Reader,

            fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
                const self: *@This() = @fieldParentPtr("interface", r);
                if (self.pos >= self.data.len) return error.EndOfStream;
                const remaining = self.data[self.pos..];
                const to_take = limit.minInt(@min(remaining.len, 17));
                const written = try w.write(remaining[0..to_take]);
                self.pos += written;
                return written;
            }
        };

        var small_buf: [32]u8 = undefined;
        var chunked = ChunkedReader{
            .data = stream_data,
            .interface = .{
                .vtable = &.{ .stream = ChunkedReader.stream },
                .buffer = &small_buf,
                .seek = 0,
                .end = 0,
            },
        };

        const got_long = (try readLine(allocator, &chunked.interface, 8192)).?;
        defer allocator.free(got_long);
        try std.testing.expectEqualStrings(long_payload, got_long);

        const got_second = (try readLine(allocator, &chunked.interface, 8192)).?;
        defer allocator.free(got_second);
        try std.testing.expectEqualStrings("second", got_second);

        try std.testing.expectEqual(@as(?[]u8, null), try readLine(allocator, &chunked.interface, 8192));
    }

    // LineTooLong drains to next newline so following line reads cleanly
    {
        var reader = Io.Reader.fixed("1234567890abcdef\nnext ok\n");
        try std.testing.expectError(error.LineTooLong, readLine(allocator, &reader, 8));

        const next = (try readLine(allocator, &reader, 8)).?;
        defer allocator.free(next);
        try std.testing.expectEqualStrings("next ok", next);
    }
}
