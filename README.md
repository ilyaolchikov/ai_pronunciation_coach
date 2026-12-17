# AI Pronunciation Coach

An English read-aloud app. Learners record a sentence, get a pronunciation score and word-level
feedback, and track progress across attempts.

| Component | Role |
| --- | --- |
| [`frontend/`](frontend/) | React and TypeScript app for recording, practice, and progress. Vite proxies requests to Django. |
| [`web/`](src/pronunciation_coach/web/) | Django Ninja API, OpenID Connect sign-in, and Django Admin for publishing reading material. |
| [`src/pronunciation_coach/`](src/pronunciation_coach/) | In-memory audio processing and CPU scoring with the pinned English int8 Pronunciada model. |
| [`compose.yaml`](compose.yaml) | Local PostgreSQL for accounts, readings, and scored attempts. |

## Run locally

Install Python 3.11 or newer, `uv`, Node.js 22.12 or newer, and Docker Compose. Run from the
repository root.

```bash
docker compose up --wait db
uv sync --locked --extra web
export DJANGO_DEBUG=1 PGPASSWORD=local-dev
uv run --no-sync python -m pronunciation_coach.web migrate
uv run --no-sync python -m pronunciation_coach.web seed_reading_library
uv run --no-sync python -m pronunciation_coach.web runserver 127.0.0.1:8000
```

In a second terminal at the repository root, start React.

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open `http://localhost:5173`. Sign in to score recordings and save practice. The first scoring
request downloads the model if it is missing from the cache.

### Reference playback

When a sentence has a reference audio URL, the practice screen plays that clip. Otherwise,
**Listen to synthesised example** reads the sentence using the browser’s speech engine. This
requires a browser with [Web Speech synthesis support](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis/speak#browser_compatibility)
and an available English voice. The voice varies by browser and device. Recording and scoring
are available in browsers that support microphone recording even if speech synthesis is unavailable.

### Learner sign-in

For learner sign-in, register a confidential OpenID Connect client using the authorization code
flow with PKCE and the callback `http://localhost:5173/accounts/oidc/coach/login/callback/`.
For Google, create a Web application OAuth client and put its credentials in a `.env` file at the
repository root.

```dotenv
COACH_OIDC_ISSUER=https://accounts.google.com
COACH_OIDC_CLIENT_ID=your-client-id
COACH_OIDC_CLIENT_SECRET=your-client-secret
```

Start or restart Django with `--env-file .env` to load these settings.

```bash
DJANGO_DEBUG=1 PGPASSWORD=local-dev \
  uv run --no-sync --env-file .env \
  python -m pronunciation_coach.web runserver 127.0.0.1:8000
```

Reload `http://localhost:5173` and select **Sign in**.

### Local staff sign-in

For local testing and library management, create a staff account and sign in at
`http://localhost:5173/admin/`. The session also works in the learner app.

```bash
DJANGO_DEBUG=1 PGPASSWORD=local-dev \
  uv run --no-sync python -m pronunciation_coach.web createsuperuser
```

Distribution attributions are in the [third-party notices](THIRD_PARTY_NOTICES.md).
