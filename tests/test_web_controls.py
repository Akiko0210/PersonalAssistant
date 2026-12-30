"""The dashboard's live controls: direct dispatch onto the Agent, the typed-
message turn wiring, one real HTTP round trip, and the embedded server's
soft-fail promise (a web page must never stop the voice agent from starting).
"""

import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from web import server as dashboard
from tests.agent_fixtures import make_agent


def make_control_agent():
    """The Agent surface the control routes touch, over real primitives."""
    agent = make_agent()

    def set_mute(muted):
        (agent.audio.muted.set if muted else agent.audio.muted.clear)()

    agent.set_mute = set_mute
    agent.sent = []
    agent.queue_typed_message = (
        lambda text, target=None: agent.sent.append((text, target)))
    return agent


class DispatchTests(unittest.TestCase):
    def test_mute_applies_and_returns_the_resulting_state(self):
        agent = make_control_agent()
        status, body = dashboard.api_control_post(agent, "mute", {"muted": True})
        self.assertEqual(status, 200)
        self.assertTrue(agent.audio.muted.is_set())
        self.assertEqual(body, {"ok": True, "muted": True,
                                "mode": "conversation_mode", "asking": None})

    def test_mute_rejects_non_boolean_payloads(self):
        agent = make_control_agent()
        for payload in ({}, {"muted": "yes"}, {"muted": 1}, [], None):
            status, body = dashboard.api_control_post(agent, "mute", payload)
            self.assertEqual(status, 400, payload)
            self.assertFalse(agent.audio.muted.is_set())

    def test_send_message_strips_validates_and_queues(self):
        agent = make_control_agent()
        status, body = dashboard.api_control_post(
            agent, "send_message", {"text": "  hello  "})
        self.assertEqual((status, body["queued"]), (200, True))
        self.assertEqual(agent.sent, [("hello", None)])
        for payload in ({}, {"text": "  "}, {"text": 3}, {"text": "x" * 5000}):
            status, _ = dashboard.api_control_post(agent, "send_message", payload)
            self.assertEqual(status, 400, payload)
        self.assertEqual(agent.sent, [("hello", None)])

    def test_send_message_carries_the_viewed_persona(self):
        # The regression this guards: a message typed into Bob's thread was
        # answered by the active persona because the target never left the page.
        agent = make_control_agent()
        status, _ = dashboard.api_control_post(
            agent, "send_message", {"text": "hi", "agent": "bob"})
        self.assertEqual(status, 200)
        self.assertEqual(agent.sent, [("hi", "bob")])
        status, _ = dashboard.api_control_post(
            agent, "send_message", {"text": "hi", "agent": "nobody"})
        self.assertEqual(status, 400)
        self.assertEqual(agent.sent, [("hi", "bob")])

    def test_unknown_action_is_404(self):
        status, _ = dashboard.api_control_post(make_control_agent(), "reboot", {})
        self.assertEqual(status, 404)

    def test_standalone_answers_honestly_both_ways(self):
        with mock.patch.object(dashboard, "agent_running", return_value=False):
            status, body = dashboard.api_control_post(None, "mute", {"muted": True})
        self.assertEqual(status, 409)
        self.assertIn("isn't running", body["error"])
        with mock.patch.object(dashboard, "agent_running", return_value=True):
            status, body = dashboard.api_control_post(None, "mute", {"muted": True})
        self.assertEqual(status, 409)
        self.assertIn("use its dashboard", body["error"])

    def test_get_state_shapes(self):
        agent = make_control_agent()
        agent.audio.muted.set()
        self.assertEqual(dashboard.api_control(agent),
                         {"agent_running": True, "muted": True,
                          "mode": "conversation_mode", "asking": None})
        with mock.patch.object(dashboard, "agent_running", return_value=False):
            self.assertEqual(dashboard.api_control(None),
                             {"agent_running": False, "muted": None,
                              "mode": None, "asking": None})

    def test_state_says_who_is_asking(self):
        # The page puts this beside the message box (#76): the user must know
        # their next message answers Bob, not the persona they were with.
        agent = make_control_agent()
        agent.asking = {"name": "Bob", "question": "Which folder?"}
        self.assertEqual(dashboard.api_control(agent)["asking"],
                         {"name": "Bob", "question": "Which folder?"})


class OlderHistoryTests(unittest.TestCase):
    STAMP = "2026-12-29T13:34:46-08:00"

    def test_reads_the_live_agents_index(self):
        live = mock.Mock()
        live.llm.memory.page_before.return_value = ([{"role": "user"}], True)
        self.assertEqual(dashboard.api_history_older(live, "bob", self.STAMP),
                         (200, {"messages": [{"role": "user"}], "more": True}))
        live.llm.memory.page_before.assert_called_once_with(
            "bob", 1798580086.0, dashboard.OLDER_PAGE)

    def test_bad_requests_and_a_standalone_page_say_why(self):
        for args, status, words in (((None, "bob", self.STAMP), 409, "running agent"),
                                    ((mock.Mock(), "nobody", self.STAMP), 400, "nobody"),
                                    ((mock.Mock(), "bob", ""), 400, "timestamp")):
            got, body = dashboard.api_history_older(*args)
            self.assertEqual(got, status)
            self.assertIn(words, body["error"])


class TypedMessageTests(unittest.TestCase):
    def test_queueing_wakes_the_idle_listener(self):
        agent = make_agent()
        agent.queue_typed_message("what's my last note?")
        self.assertEqual(agent.typed.get_nowait(),
                         ("what's my last note?", None))
        self.assertTrue(agent.interject.is_set())

    def test_a_typed_message_is_answered_and_spoken(self):
        agent = make_agent()
        agent._after_reply = lambda interrupted: None
        agent._handle_typed_message("what's my last note?")
        self.assertEqual(agent.llm.calls, ["what's my last note?"])
        self.assertEqual(agent.spoken, ["reply::what's my last note?"])

    def test_a_typed_message_is_drained_by_the_turn_loop(self):
        agent = make_agent()  # no utterances: collect returns None (idle wake)
        agent._after_reply = lambda interrupted: None
        agent.queue_typed_message("hello there")
        agent.run_conversation_turn()
        self.assertEqual(agent.llm.calls, ["hello there"])

    def test_a_message_sent_while_speaking_is_answered_next_not_later(self):
        # The off-by-one: _deliver_interjections shares its wake event with
        # the typed queue and clears it on entry, which swallowed the signal
        # for a message typed mid-reply. The loop then blocked on the mic
        # until the NEXT message woke it and popped the OLDER one, leaving
        # every answer one behind (reported 2026-09-16).
        agent = make_agent()
        agent._after_reply = lambda interrupted: None
        agent.queue_typed_message("first")      # arrives while the agent talks
        agent._deliver_interjections()          # runs before the next listen
        self.assertTrue(agent.interject.is_set())

        agent.run_conversation_turn()
        self.assertEqual(agent.llm.calls, ["first"])

    def test_the_wake_clears_once_nothing_is_waiting(self):
        # The re-arm must be conditional, or the loop would spin instead of
        # settling into a blocking listen.
        agent = make_agent()
        agent._deliver_interjections()
        self.assertFalse(agent.interject.is_set())

    def test_persona_addressing_works_typed(self):
        agent = make_agent()
        agent._after_reply = lambda interrupted: None
        switched = []
        agent._switch_agent = switched.append
        with mock.patch("voice_agent.agents.match_address",
                        return_value=("tom", "do the thing")):
            agent._handle_typed_message("Tom, do the thing")
        self.assertEqual(switched, ["tom"])
        self.assertEqual(agent.llm.calls, ["do the thing"])

    def test_a_targeted_message_switches_persona_first(self):
        agent = make_agent()  # FakeLLM.active == "alice"
        agent._after_reply = lambda interrupted: None
        switched = []
        agent._switch_agent = switched.append
        agent._handle_typed_message("what time is it", "bob")
        self.assertEqual(switched, ["bob"])
        self.assertEqual(agent.llm.calls, ["what time is it"])
        agent._handle_typed_message("hi again", "alice")  # already active
        self.assertEqual(switched, ["bob"])

    def test_an_empty_reply_is_reported_not_silent(self):
        agent = make_agent()
        agent.llm.converse = lambda text: ""
        agent._handle_typed_message("hello?")
        self.assertEqual(len(agent.spoken), 1)
        self.assertIn("empty reply", agent.spoken[0])


class HttpRoundTripTests(unittest.TestCase):
    """One pass over the wire, against the real Handler + routing."""

    def setUp(self):
        self.agent = make_control_agent()
        self.server = dashboard.build_server(0, agent=self.agent)
        threading.Thread(target=lambda: self.server.serve_forever(0.05),
                         daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def post(self, path, payload):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(payload).encode())
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_the_full_round_trip(self):
        with urllib.request.urlopen(self.base + "/api/control", timeout=2) as r:
            self.assertEqual(json.loads(r.read())["muted"], False)
        status, body = self.post("/api/control/mute", {"muted": True})
        self.assertEqual((status, body["muted"]), (200, True))
        self.assertTrue(self.agent.audio.muted.is_set())
        status, body = self.post("/api/control/send_message", {"text": "hi"})
        self.assertEqual((status, body["queued"]), (200, True))
        self.assertEqual(self.agent.sent, [("hi", None)])
        self.assertEqual(self.post("/api/control/reboot", {})[0], 404)
        self.assertEqual(self.post("/api/control/mute", {"muted": "x"})[0], 400)


class EmbeddedTests(unittest.TestCase):
    def tearDown(self):
        dashboard._embedded_agent = None

    def test_serve_embedded_marks_this_process_as_the_agent(self):
        handle = dashboard.serve_embedded(make_control_agent(), port=0)
        self.addCleanup(handle.stop)
        self.assertIsNotNone(handle.port)
        self.assertTrue(dashboard.agent_running())  # no lock probe needed

    def test_the_dashboard_comes_back_on_an_immediate_restart(self):
        # Quitting the agent and relaunching it within the minute left it with
        # no web UI at all: the dashboard page polls constantly, so its
        # just-closed connections sit in TIME_WAIT and a non-reusable bind is
        # refused (session_2026-09-16.log 00:39 and 01:12). The traffic below
        # is what creates those remnants — without it the rebind would pass
        # either way.
        first = dashboard.serve_embedded(make_control_agent(), port=0)
        port = first.port
        for _ in range(3):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/overview",
                                   timeout=5).read()
        first.stop()

        second = dashboard.serve_embedded(make_control_agent(), port=port)
        self.addCleanup(second.stop)
        self.assertEqual(second.port, port)

    def test_a_taken_port_fails_soft(self):
        first = dashboard.serve_embedded(make_control_agent(), port=0)
        self.addCleanup(first.stop)
        with self.assertLogs("dashboard", level="WARNING"):
            second = dashboard.serve_embedded(make_control_agent(),
                                              port=first.port)
        self.assertIsNone(second.port)  # dead handle, and start didn't raise
        second.stop()                   # safe on a never-bound server


if __name__ == "__main__":
    unittest.main()
