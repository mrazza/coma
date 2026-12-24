//! Manages typed, session-scoped state objects. Within a given session there is one instance
//! of each `type`.

const std = @import("std");
const builtin = @import("builtin");
const common = @import("common");
const Tool = @import("Tool.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const SystemEnvironment = types.SystemEnvironment;

const StateEntry = struct {
    ptr: *anyopaque,
    deinit_fn: ?*const fn (*anyopaque, Allocator, Io) void = null,
};

const SessionState = @This();

allocator: Allocator,
io: Io,
mutex: Io.Mutex,
arena_allocator: ArenaAllocator,
state_store: std.AutoHashMapUnmanaged(usize, StateEntry),
context_injections: std.AutoHashMapUnmanaged(*const Tool, []const u8),
system_environment: SystemEnvironment = .{},

/// Initializes a new `SessionState` instance.
///
/// `allocator` must be thread-safe; it backs `SessionState`'s internal arena allocator
/// and is used to store session state objects and internal memory.
/// `io` is used for mutex synchronization and passed to state `deinit` hooks.
/// `env` is deep-copied into the internal arena and is immutable for the lifetime of `SessionState`.
pub fn init(allocator: Allocator, io: Io, env: SystemEnvironment) Allocator.Error!SessionState {
    var arena: ArenaAllocator = .init(allocator);
    errdefer arena.deinit();
    const arena_alloc = arena.allocator();

    const cwd: ?[]const u8 = if (env.cwd) |c| try arena_alloc.dupe(u8, c) else null;
    const additional_directories: []const []const u8 = if (env.additional_directories.len > 0) blk: {
        const dirs = try arena_alloc.alloc([]const u8, env.additional_directories.len);
        for (env.additional_directories, 0..) |d, i| {
            dirs[i] = try arena_alloc.dupe(u8, d);
        }
        break :blk dirs;
    } else &.{};

    const environ_map: ?*const std.process.Environ.Map = if (env.environ_map) |src| blk: {
        const map_ptr = try arena_alloc.create(std.process.Environ.Map);
        map_ptr.* = try src.clone(arena_alloc);
        break :blk map_ptr;
    } else null;

    const temp_dir: []const u8 = if (env.temp_dir) |dir|
        if (dir.len > 0 and std.fs.path.isAbsolute(dir))
            try arena_alloc.dupe(u8, dir)
        else
            try common.fs.resolveTempDir(arena_alloc, environ_map)
    else
        try common.fs.resolveTempDir(arena_alloc, environ_map);

    return .{
        .allocator = allocator,
        .io = io,
        .mutex = .init,
        .arena_allocator = arena,
        .state_store = .{},
        .context_injections = .{},
        .system_environment = .{
            .cwd = cwd,
            .additional_directories = additional_directories,
            .temp_dir = temp_dir,
            .environ_map = environ_map,
        },
    };
}

/// Deinitializes the `SessionState`, invoking any registered state `deinit` hooks before
/// releasing the state store map, context injections, and internal arena allocator.
pub fn deinit(self: *SessionState) void {
    const arena_alloc = self.arena_allocator.allocator();
    var it = self.state_store.valueIterator();
    while (it.next()) |entry| {
        if (entry.deinit_fn) |deinit_fn| {
            deinit_fn(entry.ptr, arena_alloc, self.io);
        }
    }
    self.state_store.deinit(self.allocator);
    var ctx_it = self.context_injections.valueIterator();
    while (ctx_it.next()) |v| {
        self.allocator.free(v.*);
    }
    self.context_injections.deinit(self.allocator);
    self.arena_allocator.deinit();
    self.* = undefined;
}

/// Returns the immutable host system environment scope for the session.
pub fn getSystemEnvironment(self: *const SessionState) SystemEnvironment {
    return self.system_environment;
}

fn makeDeinitFn(comptime T: type) ?*const fn (*anyopaque, Allocator, Io) void {
    if (!@hasDecl(T, "deinit")) return null;

    const deinit_fn = @field(T, "deinit");
    const fn_info = switch (@typeInfo(@TypeOf(deinit_fn))) {
        .@"fn" => |info| info,
        else => @compileError(@typeName(T) ++ ".deinit must be a function"),
    };

    if (fn_info.return_type != void) {
        @compileError(@typeName(T) ++ ".deinit must return void");
    }

    const param_types = comptime blk: {
        const params = fn_info.param_types;
        if (params.len == 0 or (params[0] != @as(?type, *T) and params[0] != @as(?type, *const T))) {
            @compileError(@typeName(T) ++ ".deinit first parameter must be *" ++ @typeName(T) ++ " or *const " ++ @typeName(T));
        }

        var types_buf: [params.len]type = undefined;
        types_buf[0] = params[0].?;
        for (params[1..], 1..) |maybe_param, i| {
            const P = maybe_param orelse @compileError(@typeName(T) ++ ".deinit cannot have anytype parameters");
            if (P != Allocator and P != Io) {
                @compileError(@typeName(T) ++ ".deinit parameter '" ++ @typeName(P) ++ "' is unsupported; only Allocator and Io are injected");
            }
            types_buf[i] = P;
        }
        break :blk types_buf;
    };

    const TupleType = @Tuple(&param_types);
    return struct {
        fn call(raw_ptr: *anyopaque, alloc: Allocator, io: Io) void {
            var args: TupleType = undefined;
            args[0] = @ptrCast(@alignCast(raw_ptr));
            inline for (param_types[1..], 1..) |P, i| {
                args[i] = if (P == Allocator) alloc else io;
            }
            @call(.auto, deinit_fn, args);
        }
    }.call;
}

/// Retrieves a pointer to the state object of type `T`, initializing it first if it does not already exist.
///
/// If an instance of `T` does not exist in the store, memory for `T` is allocated using an internal thread-safe arena allocator.
/// This memory is managed by this struct and need not be freed by the caller.
/// If `constructor` is provided, it is invoked with the pointer to the newly allocated `T` and the internal arena `Allocator`
/// to initialize its fields. If `constructor` is `null`, the newly allocated `T` is left `undefined` for the caller to initialize.
///
/// If `T` declares a `pub fn deinit(...) void` method (accepting `(*T)`, `(*T, Allocator)`, `(*T, Io)`, `(*T, Allocator, Io)`,
/// or `(*T, Io, Allocator)`), it is invoked automatically during `SessionState.deinit()` before the internal arena is torn down.
/// Ensure `T` is properly initialized before `SessionState.deinit()` runs if `T` declares `deinit`.
///
/// Returns a pointer to the existing or newly initialized instance of `T`.
pub fn getOrInitState(self: *SessionState, comptime T: type, comptime constructor: ?fn (*T, Allocator) anyerror!void) !*T {
    const deinit_fn = comptime makeDeinitFn(T);

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);

    const obj_allocator = self.arena_allocator.allocator();
    const type_id = typeId(T);
    const store_result = try self.state_store.getOrPut(self.allocator, type_id);

    if (store_result.found_existing) {
        return @ptrCast(@alignCast(store_result.value_ptr.ptr));
    }

    errdefer _ = self.state_store.remove(type_id);

    const alloc_ptr = try obj_allocator.create(T);
    errdefer obj_allocator.destroy(alloc_ptr);

    if (constructor) |c| {
        try c(alloc_ptr, obj_allocator);
    }

    store_result.value_ptr.* = .{ .ptr = alloc_ptr, .deinit_fn = deinit_fn };
    return alloc_ptr;
}

/// Returns a pointer to the state object of type `T` if it exists in the store, or `null` if it has not been initialized.
pub fn getState(self: *SessionState, comptime T: type) ?*T {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    const entry = self.state_store.get(typeId(T)) orelse return null;
    return @ptrCast(@alignCast(entry.ptr));
}

/// Generates a unique numeric identifier for a given type `T` using the memory address of a static variable.
fn typeId(comptime T: type) usize {
    const Container = struct {
        comptime {
            _ = T;
        }
        var id: u8 = 0;
    };
    return @intFromPtr(&Container.id);
}

/// Associates additional prompt context string with a specific `Tool`.
///
/// This context will be injected ahead of the user prompt or tool result each turn.
/// This call copies the context-slice internally and so it has no lifetime requirements
/// beyond this call.
///
/// If a context association already exists for `tool`, it is overwritten.
pub fn setInjectedContext(self: *SessionState, tool: *const Tool, context: []const u8) !void {
    const context_copy = try self.allocator.dupe(u8, context);
    errdefer self.allocator.free(context_copy);

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);

    const old = try self.context_injections.fetchPut(self.allocator, tool, context_copy);
    if (old) |entry| {
        self.allocator.free(entry.value);
    }
}

/// Removes any injected context string associated with `tool`.
///
/// If no context association exists for `tool`, this function is a no-op.
pub fn clearInjectedContext(self: *SessionState, tool: *const Tool) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    const existing = self.context_injections.fetchRemove(tool);
    if (existing) |entry| {
        self.allocator.free(entry.value);
    }
}

/// Returns an owned copy of the injected context string associated with `tool`,
/// or `null` if none has been set.
///
/// The returned slice is allocated using `allocator`. The caller owns the returned memory.
pub fn getInjectedContext(self: *SessionState, allocator: Allocator, tool: *const Tool) Allocator.Error!?[]u8 {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    const value = self.context_injections.get(tool) orelse return null;
    return try allocator.dupe(u8, value);
}

/// Formats and combines all registered tool context injections into a single string to be prepended
/// to the LLM system prompt, or `null` if no context injections are present.
///
/// The resulting string is dynamically allocated using `allocator`. The caller owns the returned memory.
pub fn getInjectedContextString(self: *SessionState, allocator: Allocator) Allocator.Error!?[]const u8 {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);

    if (self.context_injections.count() == 0) return null;

    var list = std.ArrayList(u8).empty;
    defer list.deinit(allocator);

    var it = self.context_injections.iterator();
    while (it.next()) |entry| {
        try list.appendSlice(allocator, "[TOOL_CONTEXT: ");
        try list.appendSlice(allocator, entry.key_ptr.*.descriptor.name);
        try list.appendSlice(allocator, "]\n");
        try list.appendSlice(allocator, entry.value_ptr.*);
        try list.appendSlice(allocator, "\n[/TOOL_CONTEXT]\n\n");
    }

    return try list.toOwnedSlice(allocator);
}

test getOrInitState {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const DummyState = struct {
        count: u32,
        buffer: []u8,

        fn initFn(self: *@This(), allocator: Allocator) !void {
            self.count = 100;
            self.buffer = try allocator.alloc(u8, 16);
            @memset(self.buffer, 0xAB);
        }
    };

    // First call initializes
    const ptr1 = try state.getOrInitState(DummyState, DummyState.initFn);
    try std.testing.expectEqual(100, ptr1.count);
    try std.testing.expectEqual(16, ptr1.buffer.len);
    try std.testing.expectEqual(0xAB, ptr1.buffer[0]);

    // Second call returns cached pointer
    const ptr2 = try state.getOrInitState(DummyState, DummyState.initFn);
    try std.testing.expectEqual(ptr1, ptr2);
}

test "getOrInit without constructor" {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const Config = struct {
        value: i32 = 42,
    };

    const ptr1 = try state.getOrInitState(Config, null);
    ptr1.value = 123;

    const ptr2 = try state.getOrInitState(Config, null);
    try std.testing.expectEqual(123, ptr2.value);
    try std.testing.expectEqual(ptr1, ptr2);
}

test "getOrInit constructor error cleanup" {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const FailingState = struct {
        fn initFail(_: *@This(), _: Allocator) !void {
            return error.InitializationFailed;
        }
    };

    try std.testing.expectError(error.InitializationFailed, state.getOrInitState(FailingState, FailingState.initFail));
    try std.testing.expectEqual(null, state.getState(FailingState));
}

test getState {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const Config = struct {
        value: i32 = 42,
    };

    try std.testing.expectEqual(null, state.getState(Config));

    const ptr1 = try state.getOrInitState(Config, null);
    ptr1.value = 100;

    const ptr2 = state.getState(Config);
    try std.testing.expect(ptr2 != null);
    try std.testing.expectEqual(ptr1, ptr2.?);
    try std.testing.expectEqual(100, ptr2.?.value);
}

test typeId {
    const id_u32_1 = typeId(u32);
    const id_u32_2 = typeId(u32);
    const id_u64 = typeId(u64);
    const id_str = typeId([]const u8);

    try std.testing.expectEqual(id_u32_1, id_u32_2);
    try std.testing.expect(id_u32_1 != id_u64);
    try std.testing.expect(id_u32_1 != id_str);
    try std.testing.expect(id_u64 != id_str);
}

test setInjectedContext {
    const llm = @import("llm");
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const tool_desc: llm.types.Tool = .{
        .name = "dummy_tool",
        .description = "A dummy tool",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const tool = Tool.fromFn(tool_desc, tool_impl.run);

    try state.setInjectedContext(&tool, "System context info");
    const first = (try state.getInjectedContext(std.testing.allocator, &tool)).?;
    defer std.testing.allocator.free(first);
    try std.testing.expectEqualStrings("System context info", first);

    // Overwrite existing context
    try state.setInjectedContext(&tool, "Updated context info");
    const second = (try state.getInjectedContext(std.testing.allocator, &tool)).?;
    defer std.testing.allocator.free(second);
    try std.testing.expectEqualStrings("Updated context info", second);
}

test getInjectedContext {
    const llm = @import("llm");
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const tool_desc: llm.types.Tool = .{
        .name = "dummy_tool",
        .description = "A dummy tool",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const tool = Tool.fromFn(tool_desc, tool_impl.run);

    try std.testing.expectEqual(null, try state.getInjectedContext(std.testing.allocator, &tool));

    try state.setInjectedContext(&tool, "System context info");
    const ctx = (try state.getInjectedContext(std.testing.allocator, &tool)).?;
    defer std.testing.allocator.free(ctx);
    try std.testing.expectEqualStrings("System context info", ctx);
}

test clearInjectedContext {
    const llm = @import("llm");
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    const tool_desc: llm.types.Tool = .{
        .name = "dummy_tool",
        .description = "A dummy tool",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const tool = Tool.fromFn(tool_desc, tool_impl.run);

    // Clearing non-existent entry is a safe no-op
    state.clearInjectedContext(&tool);
    try std.testing.expectEqual(null, try state.getInjectedContext(std.testing.allocator, &tool));

    try state.setInjectedContext(&tool, "Some context");
    const ctx = (try state.getInjectedContext(std.testing.allocator, &tool)).?;
    defer std.testing.allocator.free(ctx);
    try std.testing.expectEqualStrings("Some context", ctx);

    state.clearInjectedContext(&tool);
    try std.testing.expectEqual(null, try state.getInjectedContext(std.testing.allocator, &tool));
}

test getInjectedContextString {
    const llm = @import("llm");
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});
    defer state.deinit();

    // Empty state returns null
    const empty_str = try state.getInjectedContextString(std.testing.allocator);
    try std.testing.expectEqual(null, empty_str);

    // Single tool context injection
    const tool_desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "Test tool description",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const tool = Tool.fromFn(tool_desc, tool_impl.run);

    try state.setInjectedContext(&tool, "Use carefully.");
    const single_str = (try state.getInjectedContextString(std.testing.allocator)).?;
    defer std.testing.allocator.free(single_str);
    const expected_single = "[TOOL_CONTEXT: test_tool]\nUse carefully.\n[/TOOL_CONTEXT]\n\n";
    try std.testing.expectEqualStrings(expected_single, single_str);
}

test "state with deinit is cleaned up on SessionState.deinit" {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});

    const DeinitState = struct {
        cleaned_up: *bool,

        pub fn deinit(self: *@This()) void {
            self.cleaned_up.* = true;
        }
    };

    var cleaned = false;
    const ptr = try state.getOrInitState(DeinitState, null);
    ptr.cleaned_up = &cleaned;

    try std.testing.expect(!cleaned);
    state.deinit();
    try std.testing.expect(cleaned);
}

test "SessionState.init default empty and deep-copied SystemEnvironment" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Default is empty
    {
        var state = try SessionState.init(allocator, io, .{});
        defer state.deinit();

        const default_env = state.getSystemEnvironment();
        try std.testing.expectEqual(null, default_env.cwd);
        try std.testing.expectEqual(@as(usize, 0), default_env.additional_directories.len);
        try std.testing.expectEqual(null, default_env.environ_map);
        if (builtin.os.tag == .windows) {
            try std.testing.expectEqualStrings("C:\\Windows\\Temp", default_env.temp_dir.?);
        } else {
            try std.testing.expectEqualStrings("/tmp", default_env.temp_dir.?);
        }
    }

    // Deep-copies cwd, temp_dir, and additional_directories so caller buffers can be overwritten and freed immediately
    const expected_tmp = if (builtin.os.tag == .windows) "C:\\custom\\temp" else "/custom/temp";
    var state = blk: {
        const cwd = try allocator.dupe(u8, "/workspace/root");
        defer {
            @memset(cwd, 'X');
            allocator.free(cwd);
        }
        const custom_tmp = try allocator.dupe(u8, expected_tmp);
        defer {
            @memset(custom_tmp, 'X');
            allocator.free(custom_tmp);
        }
        const dir1 = try allocator.dupe(u8, "/extra/path1");
        defer {
            @memset(dir1, 'X');
            allocator.free(dir1);
        }
        const dir2 = try allocator.dupe(u8, "/extra/path2");
        defer {
            @memset(dir2, 'X');
            allocator.free(dir2);
        }
        const extra_dirs = try allocator.alloc([]const u8, 2);
        defer {
            extra_dirs[0] = "";
            extra_dirs[1] = "";
            allocator.free(extra_dirs);
        }
        extra_dirs[0] = dir1;
        extra_dirs[1] = dir2;

        break :blk try SessionState.init(allocator, io, .{
            .cwd = cwd,
            .additional_directories = extra_dirs,
            .temp_dir = custom_tmp,
        });
    };
    defer state.deinit();

    const env = state.getSystemEnvironment();
    try std.testing.expectEqualStrings("/workspace/root", env.cwd.?);
    try std.testing.expectEqualStrings(expected_tmp, env.temp_dir.?);
    try std.testing.expectEqual(@as(usize, 2), env.additional_directories.len);
    try std.testing.expectEqualStrings("/extra/path1", env.additional_directories[0]);
    try std.testing.expectEqualStrings("/extra/path2", env.additional_directories[1]);
}

test "SessionState.init cleans up cleanly on OOM" {
    const tmp_env_var = if (builtin.os.tag == .windows) "TEMP" else "TMPDIR";
    const oom_env_tmp = if (builtin.os.tag == .windows) "C:\\oom\\tmp" else "/oom/tmp";

    var env_map = std.process.Environ.Map.init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put(tmp_env_var, oom_env_tmp);
    try env_map.put("FOO", "bar");

    const Helper = struct {
        fn testInit(alloc: Allocator, io: Io, map: *const std.process.Environ.Map) !void {
            const dirs = [_][]const u8{ "/extra/dir1", "/extra/dir2" };
            const custom_oom_tmp = if (builtin.os.tag == .windows) "C:\\custom\\oom\\tmp" else "/custom/oom/tmp";
            var state = try SessionState.init(alloc, io, .{
                .cwd = "/workspace/root",
                .additional_directories = &dirs,
                .temp_dir = custom_oom_tmp,
                .environ_map = map,
            });
            state.deinit();
        }
    };

    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        Helper.testInit,
        .{ std.testing.io, &env_map },
    );
}

test "state with deinit(alloc) and deinit(io) variants are cleaned up on SessionState.deinit" {
    var state = try SessionState.init(std.testing.allocator, std.testing.io, .{});

    const DeinitAllocState = struct {
        cleaned_up: *bool,
        got_allocator: *bool,

        pub fn deinit(self: *@This(), _: Allocator) void {
            self.cleaned_up.* = true;
            self.got_allocator.* = true;
        }
    };

    const DeinitIoState = struct {
        cleaned_up: *bool,
        got_io: *bool,

        pub fn deinit(self: *@This(), _: Io) void {
            self.cleaned_up.* = true;
            self.got_io.* = true;
        }
    };

    const DeinitAllocIoState = struct {
        cleaned_up: *bool,

        pub fn deinit(self: *@This(), _: Allocator, _: Io) void {
            self.cleaned_up.* = true;
        }
    };

    const DeinitIoAllocState = struct {
        cleaned_up: *bool,

        pub fn deinit(self: *@This(), _: Io, _: Allocator) void {
            self.cleaned_up.* = true;
        }
    };

    var cleaned_alloc = false;
    var got_alloc = false;
    const p1 = try state.getOrInitState(DeinitAllocState, null);
    p1.* = .{ .cleaned_up = &cleaned_alloc, .got_allocator = &got_alloc };

    var cleaned_io = false;
    var got_io = false;
    const p2 = try state.getOrInitState(DeinitIoState, null);
    p2.* = .{ .cleaned_up = &cleaned_io, .got_io = &got_io };

    var cleaned_alloc_io = false;
    const p3 = try state.getOrInitState(DeinitAllocIoState, null);
    p3.* = .{ .cleaned_up = &cleaned_alloc_io };

    var cleaned_io_alloc = false;
    const p4 = try state.getOrInitState(DeinitIoAllocState, null);
    p4.* = .{ .cleaned_up = &cleaned_io_alloc };

    state.deinit();
    try std.testing.expect(cleaned_alloc and got_alloc);
    try std.testing.expect(cleaned_io and got_io);
    try std.testing.expect(cleaned_alloc_io);
    try std.testing.expect(cleaned_io_alloc);
}

test "getOrInitState cleans up state_store entry on OOM during create" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var state = try SessionState.init(failing.allocator(), std.testing.io, .{});
    defer state.deinit();

    // Allow state_store.getOrPut (next allocation), then fail arena_allocator.create.
    failing.fail_index = failing.alloc_index + 1;

    const FailingCleanupState = struct {
        sentinel: u64,
        // Larger than the initial arena chunk so create() must request a new backing allocation.
        padding: [8192]u8 = undefined,

        pub fn deinit(self: *@This()) void {
            // Would fail or read garbage if called on an uninitialized StateEntry
            if (self.sentinel != 0xCAFEBABE) unreachable;
        }
    };

    try std.testing.expectError(error.OutOfMemory, state.getOrInitState(FailingCleanupState, null));
    try std.testing.expectEqual(null, state.getState(FailingCleanupState));
}

test "concurrent getOrInitState and setInjectedContext are thread-safe" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var state = try SessionState.init(allocator, io, .{});
    defer state.deinit();

    const SharedState = struct {
        counter: std.atomic.Value(usize),
        bufs: [8][]u8,

        fn initFn(self: *@This(), alloc: Allocator) !void {
            self.counter = std.atomic.Value(usize).init(0);
            for (&self.bufs) |*b| {
                b.* = try alloc.alloc(u8, 32);
            }
        }
    };

    const dummy_tool = Tool.fromFn(.{
        .name = "concurrent_tool",
        .description = "desc",
        .parameters = &.{},
    }, struct {
        fn run() ![]const u8 {
            return "";
        }
    }.run);

    const Worker = struct {
        fn run(s: *SessionState, tool: *const Tool, idx: usize) Io.Cancelable!void {
            const shared = s.getOrInitState(SharedState, SharedState.initFn) catch unreachable;
            _ = shared.counter.fetchAdd(1, .monotonic);

            var msg_buf: [32]u8 = undefined;
            const msg = std.fmt.bufPrint(&msg_buf, "worker-{d}", .{idx}) catch unreachable;
            s.setInjectedContext(tool, msg) catch unreachable;
            if (s.getInjectedContext(s.allocator, tool) catch unreachable) |ctx| {
                s.allocator.free(ctx);
            }
        }
    };

    var group: Io.Group = .init;
    defer group.cancel(io);

    for (0..8) |i| {
        group.async(io, Worker.run, .{ &state, &dummy_tool, i });
    }
    try group.await(io);

    const shared = state.getState(SharedState).?;
    try std.testing.expectEqual(@as(usize, 8), shared.counter.load(.monotonic));
    const final_ctx = (try state.getInjectedContext(std.testing.allocator, &dummy_tool));
    defer if (final_ctx) |ctx| std.testing.allocator.free(ctx);
    try std.testing.expect(final_ctx != null);
}

test "SessionState.init deep-copies SystemEnvironment.environ_map" {
    const allocator = std.testing.allocator;

    var map = std.process.Environ.Map.init(allocator);
    try map.put("TMPDIR", "/custom/session/tmp");
    try map.put("CUSTOM_KEY", "original_value");

    var state = try SessionState.init(allocator, std.testing.io, .{ .environ_map = &map });
    defer state.deinit();

    // Mutate and free the caller's map immediately to confirm full deep copy.
    try map.put("CUSTOM_KEY", "mutated_value");
    map.deinit();

    const copied_map = state.getSystemEnvironment().environ_map.?;
    try std.testing.expectEqualStrings("/custom/session/tmp", copied_map.get("TMPDIR").?);
    try std.testing.expectEqualStrings("original_value", copied_map.get("CUSTOM_KEY").?);
}

test "SessionState.init resolves temp_dir from explicit override, TMPDIR, and POSIX fallbacks" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Explicit absolute temp_dir takes precedence over TMPDIR
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "/env/tmp/path");

        var state = try SessionState.init(allocator, io, .{
            .temp_dir = "/explicit/tmp/path",
            .environ_map = &map,
        });
        defer state.deinit();

        try std.testing.expectEqualStrings("/explicit/tmp/path", state.getSystemEnvironment().temp_dir.?);
    }

    // 2. Empty or relative explicit temp_dir falls back to TMPDIR
    inline for (.{ "", "relative/tmp", "." }) |bad_dir| {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "/env/tmp/fallback");

        var state = try SessionState.init(allocator, io, .{
            .temp_dir = bad_dir,
            .environ_map = &map,
        });
        defer state.deinit();

        try std.testing.expectEqualStrings("/env/tmp/fallback", state.getSystemEnvironment().temp_dir.?);
    }

    // 3. Custom absolute TMPDIR without explicit temp_dir
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "/custom/tmp/path");

        var state = try SessionState.init(allocator, io, .{ .environ_map = &map });
        defer state.deinit();

        try std.testing.expectEqualStrings("/custom/tmp/path", state.getSystemEnvironment().temp_dir.?);
    }

    // 4. Empty, missing, or relative TMPDIR falls back to /tmp
    const fallback_cases = [_]?[]const u8{ null, "", "relative/tmp", "." };
    for (fallback_cases) |maybe_tmpdir| {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        if (maybe_tmpdir) |val| try map.put("TMPDIR", val);

        var state = try SessionState.init(allocator, io, .{ .environ_map = &map });
        defer state.deinit();

        try std.testing.expectEqualStrings("/tmp", state.getSystemEnvironment().temp_dir.?);
    }
}
