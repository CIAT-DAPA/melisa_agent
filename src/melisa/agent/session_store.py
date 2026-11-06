"""Per-session store for the structured AgentMemory.

Gradio keeps the TEXT history per browser session, but the structured
``AgentMemory`` (location, country, detail level, ...) must also survive
across turns of the same session — the Location skill's rule "only search
again when the location changes" depends on it.

This store maps Gradio's ``session_hash`` to one ``AgentMemory``, with a
simple LRU cap so long-running servers do not grow without bound.
"""

import logging
from collections import OrderedDict

from melisa.agent.memory import AgentMemory

logger = logging.getLogger(__name__)


class SessionStore:
    """In-memory, LRU-capped map of session id -> ``AgentMemory``.

    Args:
        max_sessions: Maximum number of sessions kept; when exceeded the
            least-recently-used session is evicted (its user simply gets
            a fresh memory on their next message).
    """

    def __init__(self, max_sessions: int = 500) -> None:
        self._max_sessions = max_sessions
        self._sessions: "OrderedDict[str, AgentMemory]" = OrderedDict()

    def get(self, session_id: str) -> AgentMemory:
        """Return the memory for a session, creating it when missing.

        Args:
            session_id: Gradio's ``session_hash`` (or any stable id).

        Returns:
            The session's ``AgentMemory``; the same instance is returned
            on every call for that id, so writes persist across turns.
        """
        # Known session: refresh its LRU position and return it.
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]

        # New session: create a fresh memory for it.
        memory = AgentMemory()
        self._sessions[session_id] = memory

        # Evict the least-recently-used sessions while over the cap, so
        # the store's size stays bounded on long-running servers.
        while len(self._sessions) > self._max_sessions:
            evicted_id, _ = self._sessions.popitem(last=False)
            logger.info("Session store evicted session %s", evicted_id)

        return memory
