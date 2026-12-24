//! Configuration of an ACP server.

const std = @import("std");
const build_options = @import("build_options");
const Provider = @import("llm").Provider;
const SessionConfig = @import("agent").types.SessionConfig;
const shared_api = @import("shared_api.zig");

const Config = @This();

/// Borrowed LLM provider pointer; must outlive all sessions created by the server.
provider: *Provider,
/// Default configuration template copied into each new session via `Session.init`.
/// Value and string slices only need to outlive `Server.run`, while each `*const Tool`
/// target in `tools` (and its descriptor) must outlive all created sessions.
default_session_config: SessionConfig,
/// Implementation metadata advertised in the `initialize` response's `agentInfo` field.
/// Defaults to COMA's package name and version; set to `null` to omit.
agent_info: ?shared_api.Implementation = .{
    .name = "coma",
    .title = "COMA",
    .version = build_options.version,
},
