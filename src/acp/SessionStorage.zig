//! Manages the storage and tracking of sessions in an ACP server.
//!
//! This struct is NOT thread-safe.

const std = @import("std");
const builtin = @import("builtin");
const agent = @import("agent");
const mcp = @import("mcp");

const Allocator = std.mem.Allocator;
const Io = std.Io;

/// ACP session storage container.
const SessionStorage = @This();

allocator: Allocator,
sessions: std.StringHashMapUnmanaged(*SessionState),
session_counter: u64,

/// Holds state for an active ACP session, including its unique ID, underlying `agent.Session`,
/// and any owned MCP `ToolSet` backing the session's MCP tools.
pub const SessionState = struct {
    id: []const u8,
    session: agent.Session,
    mcp_tool_set: ?mcp.ToolSet = null,
};

/// Initializes an empty `SessionStorage` instance.
pub fn init(allocator: Allocator) SessionStorage {
    return .{ .allocator = allocator, .sessions = .{}, .session_counter = 0 };
}

/// Frees all stored session states, IDs, and internal map memory.
pub fn deinit(self: *SessionStorage) void {
    var it = self.sessions.valueIterator();
    while (it.next()) |state_ptr| {
        const state = state_ptr.*;
        // Deinit `session` before `mcp_tool_set` because `session` borrows
        // `*const agent.Tool` pointers and descriptor slices owned by `mcp_tool_set`.
        state.session.deinit();
        if (state.mcp_tool_set) |*ts| ts.deinit();
        self.allocator.free(state.id);
        self.allocator.destroy(state);
    }
    self.sessions.deinit(self.allocator);
}

/// Tuple type representing the argument types required by `agent.Session.init`.
pub const SessionInitArgs = std.meta.ArgsTuple(@TypeOf(agent.Session.init));

/// Creates and stores a new `SessionState` with an auto-generated session ID.
///
/// `agent.Session.init` deep-copies all `SessionConfig` value and string data;
/// borrowed interface references (`provider` and each `*const Tool` target) must
/// outlive the stored session.
pub fn createSession(self: *SessionStorage, args: SessionInitArgs) !*SessionState {
    return self.createSessionWithMcp(args, null);
}

/// Creates and stores a new `SessionState` with an auto-generated session ID and
/// optional MCP `ToolSet` ownership.
///
/// On error, this function cleans up its own `session` via `errdefer` and does NOT
/// deinit `mcp_tool_set`, leaving `mcp_tool_set` owned by the caller until this
/// call succeeds.
pub fn createSessionWithMcp(
    self: *SessionStorage,
    args: SessionInitArgs,
    mcp_tool_set: ?mcp.ToolSet,
) !*SessionState {
    const session_id = try std.fmt.allocPrint(self.allocator, "session_{}", .{self.session_counter});
    errdefer self.allocator.free(session_id);

    const session_state = try self.allocator.create(SessionState);
    errdefer self.allocator.destroy(session_state);

    var session = try @call(.auto, agent.Session.init, args);
    errdefer session.deinit();
    session_state.* = .{
        .id = session_id,
        .session = session,
        .mcp_tool_set = mcp_tool_set,
    };

    try self.sessions.put(self.allocator, session_id, session_state);

    self.session_counter += 1;
    return session_state;
}

/// Retrieves a pointer to a `SessionState` by its session ID.
///
/// Returns `error.SessionNotFound` if no session matches `id`.
pub fn getSession(self: *const SessionStorage, id: []const u8) !*SessionState {
    return self.sessions.get(id) orelse return error.SessionNotFound;
}

const testing = @import("testing");

test createSession {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock_provider: testing.MockProvider = .{};

    var session_storage = init(allocator);
    defer session_storage.deinit();
    const session_state = try session_storage.createSession(.{
        allocator, io, mock_provider.provider(),
        .{
            .model = .{
                .id = "mock-model",
                .display_name = "Mock Model",
            },
            .tools = &.{},
        },
    });
    const session = session_state.session;
    try std.testing.expectEqualStrings("session_0", session_state.id);
    try std.testing.expectEqual(mock_provider.provider(), session.provider);
}

test getSession {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock_provider: testing.MockProvider = .{};

    var session_storage = init(allocator);
    defer session_storage.deinit();

    const session_state = try session_storage.createSession(.{
        allocator, io, mock_provider.provider(),
        .{
            .model = .{
                .id = "mock-model",
                .display_name = "Mock Model",
            },
            .tools = &.{},
        },
    });
    const session = &session_state.session;
    try std.testing.expectEqual(mock_provider.provider(), session.provider);

    const retrieved_session_state = try session_storage.getSession("session_0");
    try std.testing.expectEqual(&retrieved_session_state.session, session);

    const session_not_found = session_storage.getSession("session_1");
    try std.testing.expectError(error.SessionNotFound, session_not_found);
}

test "createSessionWithMcp stores ToolSet, deinits session first, and preserves caller ownership on error" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const script =
        \\while IFS= read -r line; do
        \\  case "$line" in
        \\    *'"method":"initialize"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}}}}\n' "$id"
        \\      ;;
        \\    *'"method":"tools/list"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping_tool","inputSchema":{"type":"object"}}]}}\n' "$id"
        \\      ;;
        \\  esac
        \\done
    ;

    // 1. Success path: ownership transfers and SessionStorage.deinit cleans up cleanly.
    {
        var mock_provider: testing.MockProvider = .{};
        defer mock_provider.deinit();

        var tool_set = try mcp.ToolSet.init(allocator, io, &.{.{
            .name = "srv",
            .command = "sh",
            .args = &.{ "-c", script },
            .stderr = .ignore,
        }}, .{});

        var session_storage = init(allocator);
        defer session_storage.deinit();

        const state = try session_storage.createSessionWithMcp(.{
            allocator, io, mock_provider.provider(),
            .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                .tools = tool_set.tools(),
            },
        }, tool_set);
        try std.testing.expect(state.mcp_tool_set != null);
        try std.testing.expectEqual(@as(usize, 1), state.session.tools.len);
        try std.testing.expectEqualStrings("srv_ping_tool", state.session.tools[0].descriptor.name);
    }

    // 2. Error path: `sessions.put` OOM leaves `tool_set` owned by caller (no double-deinit or leak).
    {
        var mock_provider: testing.MockProvider = .{};
        defer mock_provider.deinit();

        var tool_set = try mcp.ToolSet.init(allocator, io, &.{.{
            .name = "srv",
            .command = "sh",
            .args = &.{ "-c", script },
            .stderr = .ignore,
        }}, .{});
        defer tool_set.deinit();

        // Fail on the 3rd allocation in SessionStorage (0: session_id, 1: SessionState, 2: sessions.put)
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 2 });
        var session_storage = init(failing.allocator());
        defer session_storage.deinit();

        try std.testing.expectError(error.OutOfMemory, session_storage.createSessionWithMcp(.{
            allocator, io, mock_provider.provider(),
            .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                .tools = tool_set.tools(),
            },
        }, tool_set));
    }
}
