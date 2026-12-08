Deployment
==========

This document covers local development setup, Docker deployment, and production
architecture.

.. contents:: On this page
   :local:
   :depth: 2

Requirements
------------

- Python 3.11 (3.10 minimum)
- An OpenAI API key
- ``besser-agentic-framework == 4.5.3`` — the version
  is pinned because ``patches/websocket_platform.py`` is vendored over it
  (see `Vendored BAF patch`_). No extras: what the agent
  uses from BAF's ``llms`` and ``extras`` sets (the OpenAI and Anthropic SDKs,
  LangChain, ChromaDB) is listed in ``requirements.txt`` with the same bounds,
  and the rest of those sets (transformers, spaCy, OpenCV, librosa,
  scikit-learn, ...) is never imported.

Local Development
-----------------

.. code-block:: bash

   # Create virtual environment
   python -m venv venv

   # Activate (Linux/macOS)
   source venv/bin/activate

   # Activate (Windows PowerShell)
   .\\venv\\Scripts\\Activate.ps1

   # Install dependencies
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e .

   # Configure
   cp config_example.yaml config.yaml
   # Edit config.yaml with your OpenAI API key

   # Run
   python modeling_agent.py

The agent listens on ``ws://0.0.0.0:8765`` by default.

Docker
------

.. code-block:: bash

   # Build
   docker build -t modeling-agent .

   # Run
   docker run -p 8765:8765 --env-file .env modeling-agent

The image is ``python:3.11-slim``. Its entrypoint
(``python -m app.container_config``) **generates ``config.yaml`` from the
environment** at container start, so no config file
needs to be baked in or mounted. It prints the generated config for
debugging but redacts the ``api_key`` line, so the key never reaches the
container logs.

Minimum ``.env``:

.. code-block:: text

   OPENAI_API_KEY=sk-proj-...

Anything from the environment-variable table in :doc:`configuration` can be
added — most usefully ``BESSER_BACKEND_URL`` (without it, every diagram
validation inside a container fails with connection-refused) and the
``BESSER_AGENT_MODEL_*`` tier overrides.

Vendored BAF patch
~~~~~~~~~~~~~~~~~~

The Dockerfile copies ``patches/websocket_platform.py`` over the
pip-installed framework file:

.. code-block:: dockerfile

   COPY patches/websocket_platform.py \
       /usr/local/lib/python3.11/site-packages/baf/platforms/websocket/websocket_platform.py

Stock BAF (checked up to 4.5.3) deletes the ``_connections`` slot unconditionally when a
WebSocket closes. Because the frontend appends a stable ``?user_id=``
parameter (so conversation memory survives reconnects), the two sockets a
browser tab opens — the assistant widget and the workspace drawer — share one
session key, and a closing socket would evict the live one, silently dropping
the agent's replies. The vendored file adds an ownership-guarded delete plus
reply-route-to-sender, and is also where the BYOK variables are kept with their
socket and the per-request BYOK context var is set and reset.

**Re-vendor this file if the pinned BAF version changes.** At startup
``app.baf_patch.install()`` refuses to run when the installed BAF is not the
version pinned in ``requirements.txt``.

Production Architecture
-----------------------

The agent is **one of three services deployed together**. They share a Docker
network and sit behind a single nginx reverse proxy that terminates TLS:

.. code-block:: text

   nginx (:443, TLS)
     ├── /                → besser-wme-frontend   (:8080)  React/TypeScript SPA
     ├── /besser_api      → besser-wme-backend    (:9000)  BESSER backend + generators
     └── /agent           → besser-wme-modeling-agent (:8765)  this service (WebSocket)

Each container binds only to ``127.0.0.1`` on the host; nginx is the only
public listener.

Compose service
~~~~~~~~~~~~~~~

The agent's service definition, with the hardening the production stack uses:

.. code-block:: yaml

   besser-wme-modeling-agent:
     image: <registry>/modeling_agent:<tag>
     container_name: besser-wme-modeling-agent
     init: true
     env_file:
       - ./.env.modeling-agent
     environment:
       PYTHONUNBUFFERED: "1"
       PYTHONDONTWRITEBYTECODE: "1"
       BESSER_BACKEND_URL: http://besser-wme-backend:9000
       BESSER_AGENT_ALLOW_CUSTOM_BASE_URL: "false"
       LOG_PROMPTS: "false"
     ports:
       - "127.0.0.1:8765:8765"
     restart: unless-stopped
     stop_grace_period: 45s
     security_opt:
       - no-new-privileges:true
     cap_drop:
       - ALL
     pids_limit: 256
     cpus: 1.5
     mem_limit: 1536m
     networks:
       - besser_network

Note two deliberate settings:

- ``BESSER_BACKEND_URL`` points at the backend **service name** on the shared
  Docker network, not at localhost.
- ``BESSER_AGENT_ALLOW_CUSTOM_BASE_URL: "false"`` closes the SSRF surface of
  a BYOK request supplying its own API base URL. Enable it only where a
  private gateway or a local model endpoint genuinely needs to be reachable.

Nginx configuration
~~~~~~~~~~~~~~~~~~~

The WebSocket location needs the upgrade headers and a long read timeout —
a complete-system generation can take a while, and a short timeout drops the
connection mid-flight:

.. code-block:: nginx

   # Internal subrequest used to verify the session before the upgrade.
   location = /_besser_agent_auth {
       internal;
       proxy_pass http://127.0.0.1:9000/besser_api/github/auth/verify;
       proxy_pass_request_body off;
   }

   location = /agent {
       auth_request /_besser_agent_auth;
       proxy_pass http://127.0.0.1:8765/;
       proxy_http_version 1.1;
       proxy_set_header Upgrade $http_upgrade;
       proxy_set_header Connection "upgrade";
       proxy_set_header Host $host;
       proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
       proxy_read_timeout 86400;
   }

The ``auth_request`` gate lets nginx verify the user's session before
permitting the upgrade; the agent still validates message semantics itself.

The chat's per-address cap on the server key (:ref:`chat-caps`) needs the
client's address: set ``BESSER_TRUSTED_PROXIES`` to the address the agent sees
nginx connect from (with the compose file above, the Docker network's
gateway). Until then only the per-connection cap applies, and the
``X-Forwarded-For`` header is ignored. The per-connection cap is keyed on an
id the client chooses (``?user_id=``), so it bounds an honest editor but not
deliberate spend: the server key has no abuse protection until
``BESSER_TRUSTED_PROXIES`` enables the per-address cap.

CORS is enforced independently by the agent: ``platforms.websocket.origins``
in ``config.yaml`` whitelists the browser origins allowed to open a socket.

The Docker entrypoint writes the key, so a container is restricted by default.
Set the two allowed host origins per deployment:

.. code-block:: bash

   BESSER_AGENT_WS_ORIGIN=https://editor.besser-pearl.org
   BESSER_AGENT_WS_ORIGIN_ALT=https://<your-second-host>

The generated file also whitelists ``http://localhost`` on ports 8080, 5173 and
3000 for local development.

.. warning::

   If the ``origins`` key is absent from ``config.yaml``, BAF accepts a
   WebSocket from **any** origin — it is not a deny-by-default setting. If you
   mount your own ``config.yaml`` over the generated one, carry the key across.

Health Monitoring
-----------------

The WebSocket port also answers a plain ``GET /health`` (or ``/healthz``)
without opening a WebSocket and without calling a model (``src/app/handshake.py``,
installed by ``patches/websocket_platform.py`` as the server's
``process_request`` hook):

.. code-block:: console

   $ curl -s http://localhost:8765/health
   {"status": "ok", "service": "modeling-agent", "protocolVersion": "2.7"}

The socket only listens once BAF has started, so ``200`` means the
agent is ready for messages (``503`` with ``"status": "starting"`` is reserved
for a server that answers before that). With an assistant engine configured
the body adds ``"engine": "claude-code"`` / ``"codex"``; it never carries a model
name or a credential. When ``BESSER_LOCAL_TOKEN`` is set (the desktop app, see
:doc:`configuration`), ``/health`` needs ``?token=<token>`` or the
``X-BESSER-Local-Token`` header too, else ``401``.

The image's healthcheck (``src/app/healthcheck.py``) requests ``/health`` (with
the token header when ``BESSER_LOCAL_TOKEN`` is set; the handshake answers it
and opens no session) and reads the agent's open file descriptors from
``/proc``:

.. code-block:: dockerfile

   HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
       CMD python -m app.healthcheck || exit 1

It reports ``unhealthy`` when the server does not answer, when ``/health``
does not answer ``200``, or when the agent (PID 1) holds more than 90% of its
soft open-file limit. A TCP connect alone is not enough: the kernel completes
it on a listening socket nobody serves, so a dead serve loop or an agent out of
descriptors would still pass. To see the count by hand:
``docker exec besser-wme-modeling-agent sh -c 'ls /proc/1/fd | wc -l'``.

.. warning::

   The socket opens a few seconds after container start: BAF trains no
   classifier (no state has an intent) and the UML specification index builds
   in the background. A container still not listening after the 60 s
   ``start-period`` has a real fault, not a slow boot.

- **WebSocket keep-alive:** handled by the BESSER framework.
- **Logs:** the agent logs to stdout. Use Docker log drivers (the production
  stack caps at ``max-size: 10m``, ``max-file: 3``) or ``journalctl`` under
  systemd.
- **Docker logs:** ``docker logs besser-wme-modeling-agent``.

Systemd Service
~~~~~~~~~~~~~~~

For a non-containerized install:

.. code-block:: ini

   [Unit]
   Description=Modeling Agent
   After=network.target

   [Service]
   Type=simple
   User=besser
   WorkingDirectory=/opt/modeling-agent
   ExecStart=/opt/modeling-agent/venv/bin/python modeling_agent.py
   Restart=on-failure
   RestartSec=5
   EnvironmentFile=/etc/modeling-agent/env

   [Install]
   WantedBy=multi-user.target

Desktop Bundle
--------------

The BESSER desktop app bundles the agent into its own Python
(``packages/desktop/scripts/bundle-python.mjs`` in the Web Modeling Editor) and
installs its dependencies from a hash-locked file at this repository's root,
with ``pip install --require-hashes --no-deps``:

``requirements-desktop.lock``, with no TensorFlow: since 8.2.0 the agent trains
and imports no BAF intent classifier at all, so the launcher's lexical
replacement of BAF's Keras classifier is no longer needed (it stays harmless).
The TensorFlow variant and ``--with-tensorflow`` are gone (the desktop's bundle
script refuses that flag).

It is ``uv pip compile --universal --generate-hashes`` for Python 3.11 (one
file for Linux x64, macOS arm64/x64 and Windows x64), generated from
``requirements.txt`` by ``scripts/lock_desktop.py``. Refresh it in the same
commit as any change to ``requirements.txt``:

.. code-block:: bash

   pip install uv
   python scripts/lock_desktop.py            # keeps every pin it can (uv preferences)
   python scripts/lock_desktop.py --upgrade  # moves every pin forward
   python scripts/lock_desktop.py --check    # what CI's lint job runs

``tests/test_desktop_lock.py`` checks offline that every requirement is pinned
with hashes; CI re-runs uv and fails on a stale lock.

**Left out of the lock** (``EXCLUDED`` in the script), because a dependency
requires them but the agent never imports them:

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Package
     - Required by
     - Why it is not needed
   * - ``pyarrow`` (~165 MB)
     - ``streamlit`` (BAF)
     - Only ``st.dataframe`` and friends import it, inside functions; the agent
       never starts BAF's Streamlit UI.
   * - ``onnxruntime`` (~75 MB)
     - ``chromadb``
     - Chroma's default local embedding function; the agent passes
       ``OpenAIEmbeddings``.
   * - ``kubernetes`` (~20 MB)
     - ``chromadb``
     - Chroma's distributed segment directory; the agent runs an embedded client.

Checked with a Python 3.11 environment installed from
``requirements-desktop.lock`` alone (no TensorFlow, none of the three): the full
unit suite passes, and the agent started through the desktop launcher
(``besser_sidecar.py --lexical-ic-fallback``) answers ``GET /health`` with ``200``
after about 4 s. A full ``pip install -r requirements.txt`` (Docker, CI) still
installs them; it does not use ``--no-deps``.

Scaling Considerations
----------------------

- **Rate limiting:** handled by the provider API. The shared LLM client is
  patched once at its network-call layer (``src/llm/retry.py``) to
  retry 429 and 5xx with bounded backoff — ``MAX_ATTEMPTS = 4``, ~5 s of
  backoff sleep per call, with the SDK's own retries off so they do not
  multiply. Non-429 4xx responses fail fast rather than
  burning the backoff budget, because under concurrency a pile-up of workers
  each parked on a doomed retry is what wedges the service.
- **Per-message LLM cost:** routing costs exactly one classifier-tier call per
  message (``get_or_classify`` caches on the BAF event id), not one per
  transition condition. Calls per turn type, tier prices and where the
  running totals are logged: :ref:`cost-and-model-routing`.
- **Request parsing:** parsed requests are cached per-event via
  ``id(session.event)``, avoiding 3–5 redundant JSON parses per message.
- **Session reaping:** BAF keeps sessions (and their event-loop threads) alive
  after disconnect so a reconnect can resume. Over days of uptime those
  orphaned threads accumulate until the process hits the OS thread limit
  (``RuntimeError: can't start new thread``). A reaper thread started by
  ``modeling_agent.py`` runs every 10 minutes and closes any session with no
  tracked connection that has been disconnected for longer than
  ``GRACE_PERIOD_SECONDS`` (300 s). It also runs the expiry of the
  per-session stores registered in ``src/common/session_store.py``, which reaps
  conversation memories idle for more than an hour. A connected tab's keep-alive
  heartbeat keeps its conversation in use, so the hour only starts once the tab
  is gone.
- **Session event loops:** each BAF session runs its own asyncio loop, and BAF
  4.5.3 does not close it when the session ends. Until the garbage collector
  reached it, each closed session kept one epoll descriptor and two sockets
  open, and after days of traffic the agent ran out of file descriptors
  (``OSError: [Errno 24] Too many open files``). ``src/app/session_loops.py``,
  installed at startup, closes the loop when its session ends, wakes it at
  once instead of at its next timer, and joins it for at most 30 s so a
  session busy in a long turn cannot block the reaper.
- **Session continuity:** conversation memory is keyed on the v2 payload's
  ``sessionId``, which survives reconnects — see :doc:`architecture`.

Security
--------

- Never commit API keys to the repository. ``config.yaml`` is gitignored, and
  the Docker entrypoint redacts the key from its own debug output.
- Use environment variables or secrets management in production.
- Inside Docker the agent binds ``0.0.0.0``, but the published port is bound
  to ``127.0.0.1`` on the host so only nginx can reach it. Outside Docker,
  restrict with a firewall or bind ``127.0.0.1`` directly.
- WebSocket connections are unencrypted by default. Terminate TLS at nginx
  and serve the agent as ``wss://<host>/agent``.
- Set ``platforms.websocket.origins`` to the exact browser origins allowed to
  connect. When unset, **any** origin is accepted.
- Keep ``BESSER_AGENT_ALLOW_CUSTOM_BASE_URL`` off on a hosted deployment: it
  gates whether a user-supplied BYOK config may redirect calls to an arbitrary
  base URL.
- Leave ``LOG_PROMPTS`` off outside local debugging — it logs full prompts,
  which contain the user's model and message content.
- Run with ``no-new-privileges``, ``cap_drop: ALL``, and pid/cpu/memory limits
  as shown in the compose snippet above.
