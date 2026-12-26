# Build and run it

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for
you), [Docker Desktop](https://www.docker.com/products/docker-desktop/), running,
[Node.js](https://nodejs.org/) (a current release: at least 22.22.2, 24.15 or 26) and an OpenAI API
key. The key is needed even to look at the page: without one the app stops at start-up and says so.

1. **Get the project,** and go into its folder. Run every later command from there.

   ```bash
   git clone https://github.com/ABHINAV02112001/rag-engine.git
   cd rag-engine
   ```

2. **Install the Python packages.** Reads the exact versions from `uv.lock`.

   ```bash
   uv sync
   ```

3. **Make your settings file,** then open `.env` and fill it in
   ([what goes in it](#what-to-put-in-env)).

   ```bash
   cp .env.example .env          # PowerShell: Copy-Item .env.example .env
   ```

4. **Start the database.** Runs Postgres in Docker, in the background. Your data stays in a Docker
   volume when it stops.

   ```bash
   docker compose up -d
   ```

5. **Prepare the database.** The first command turns on pgvector, the vector search extension. The
   second creates the tables and says when they are ready; run it again after an update that adds a
   file to `migrations/`. The third gives the web app's own database login the password you chose in
   `APP_DATABASE_URL`.

   ```bash
   uv run python -m src.common.db
   uv run alembic upgrade head
   uv run python -m src.common.db set-web-password
   ```

6. **Build the page.** `npm ci` installs the exact packages in the lock file; `npm run build` checks
   the types and writes the finished page to `web/dist/`, which the API serves.

   ```bash
   cd web
   npm ci
   npm run build
   cd ..
   ```

7. **Start the app,** then open <http://127.0.0.1:8000>. It serves the page and the API at one
   address that only your computer can reach. Ctrl+C stops it.

   ```bash
   uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```

**The sample document (optional).** "Try the sample document" needs it stored once. Download the
NIST PDF as [`eval/sources.md`](../eval/sources.md) says, then count the cost and store it (about a
twentieth of a cent):

```bash
uv run python -m src.api.jobs ingest-sample --dry-run    # free: counts pages, chunks and the cost
uv run python -m src.api.jobs ingest-sample --yes        # pays for the embeddings and stores it
```

Uploads and questions cost money on your OpenAI account: a question about a cent, a 48-page PDF
about a twentieth of a cent. The caps in [the README](../README.md#the-web-apps-limits) stop the app
before it spends more.

## What to put in `.env`

Never commit `.env`. It holds your secrets and git ignores it.

**Use only letters, numbers and hyphens in the two database passwords.** They are written inside a
web-style address, where `@`, `/`, `%`, `$` and spaces each break something: the password is cut
short, changed, or read as part of the address.

| Setting | Needed for | Notes |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | the database | Choose a password (letters, numbers and hyphens). Docker refuses to start without it. |
| `DATABASE_URL` | the database | **Required: there is no default.** Write it as `postgresql://rag:YOUR_PASSWORD@127.0.0.1:5440/rag`, with the same password as above (`rag` is the default user and database name). The port is **5440**, which avoids clashing with a Postgres already installed on your computer. |
| `APP_DATABASE_URL` | the web app | The web app's own login: `postgresql://rag_web:ANOTHER_PASSWORD@127.0.0.1:5440/rag`. A different password, of at least 16 letters, numbers and hyphens. |
| `SESSION_SECRET` | the web app | A long random string that signs the session tokens, at least 32 characters. `.env.example` has a command that makes one. |
| `OPENAI_API_KEY` | the web app, embeddings, answers, the judge | The web app does not start without it. Not needed for the tests or the free stub and oracle runs. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | tracing | Optional, and off in `.env.example`. Only a developer's own check (`eval/trace_check.py`) uses them. The web app never traces, whatever they say. |

If `DATABASE_URL` is missing, empty, or still holds the `<same password as above>` placeholder
from `.env.example`, every command that needs the database stops and says so in plain words; it
never guesses an address or a password. Docker publishes the database on `127.0.0.1` only, so
other computers on your network cannot reach it.
