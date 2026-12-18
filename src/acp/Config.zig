//! Configuration of an ACP server.

const std = @import("std");
const Provider = @import("llm").Provider;
const SessionConfig = @import("agent").types.SessionConfig;

const Config = @This();

/// Borrowed LLM provider pointer; must outlive all sessions created by the server.
provider: *Provider,
/// Default configuration template copied into each new session via `Session.init`.
/// Value and string slices only need to outlive `Server.run`, while each `*const Tool`
/// target in `tools` (and its descriptor) must outlive all created sessions.
default_session_config: SessionConfig,
