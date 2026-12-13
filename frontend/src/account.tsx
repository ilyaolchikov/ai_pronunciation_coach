import { useEffect, useState, type FormEvent, type ReactNode } from "react";

type AuthConfig = { csrf_token: string; sign_in_url: string | null; signed_in: boolean };
type Profile = { display_name: string; timezone: string; weekly_goal: number | null };

async function accountRequest(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    if (response.status === 401) throw new Error("Your session has ended. Sign in again.");
    if (response.status === 403) throw new Error("Reload the page and try again.");
    if (response.status === 422) {
      const data: { detail?: { msg: string }[] } = await response.json();
      throw new Error(data.detail?.[0]?.msg?.replace(/^Value error, /, "") || "Check your profile fields.");
    }
    throw new Error("The account service is unavailable. Try again.");
  }
  return response;
}

export function Account({ page, children }: {
  page: "practice" | "profile" | "library" | "history" | "progress";
  children: (signedIn: boolean | undefined, canSignIn: boolean, csrfToken: string | undefined) => ReactNode;
}) {
  const [config, setConfig] = useState<AuthConfig>();
  const [error, setError] = useState("");
  const [working, setWorking] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function loadAccount() {
      const response = await accountRequest("/auth/config", { signal: controller.signal });
      setConfig(await response.json());
    }
    loadAccount().catch((error: Error) => {
      if (!controller.signal.aborted) setError(error.message);
    });
    return () => controller.abort();
  }, []);

  const signedIn = config?.signed_in;

  async function signOut() {
    if (!config) return;
    setWorking(true);
    setError("");
    try {
      await accountRequest("/auth/logout", { method: "POST", headers: { "X-CSRFToken": config.csrf_token } });
      window.location.assign("/");
    } catch (error) {
      setError((error as Error).message);
      setWorking(false);
    }
  }

  return (
    <>
      <a className="skip-link" href="#content">Skip to content</a>
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href="/">Pronunciation Coach</a>
          <nav className="site-nav" aria-label="Coach navigation">
            <a href="/" aria-current={page === "practice" ? "page" : undefined}>Practice</a>
            <a href="/library" aria-current={page === "library" ? "page" : undefined}>Library</a>
            {signedIn && <a href="/progress" aria-current={page === "progress" || page === "history" ? "page" : undefined}>Progress</a>}
          </nav>
          <div className="session-actions">
            {signedIn && <details className="account-menu">
              <summary>Account</summary>
              <div className="account-options">
                <a href="/profile">Profile</a>
                <button className="secondary" type="button" disabled={working}
                  onClick={() => void signOut()}>Sign out</button>
              </div>
            </details>}
            {signedIn === false && config?.sign_in_url && (
              <form id="learner-sign-in" method="post" action={config.sign_in_url} onSubmit={(event) => {
                const next = event.currentTarget.elements.namedItem("next");
                if (next instanceof HTMLInputElement) next.value = window.location.pathname + window.location.search;
              }}>
                <input type="hidden" name="csrfmiddlewaretoken" value={config.csrf_token} />
                <input type="hidden" name="timezone" value={Intl.DateTimeFormat().resolvedOptions().timeZone ?? ""} />
                <input type="hidden" name="next" value={window.location.pathname + window.location.search} />
                <button className="secondary" type="submit">Sign in</button>
              </form>
            )}
          </div>
        </div>
      </header>
      <main id="content" tabIndex={-1}>
        {error && <p className="error" role="alert">{error}</p>}
        {page === "profile" && (signedIn && config
          ? <ProfileEditor token={config.csrf_token} />
          : <p>{!config ? "Checking sign-in…" : config.sign_in_url
            ? "Sign in to view your profile." : "Sign-in is unavailable."}</p>)}
        {children(signedIn, Boolean(config?.sign_in_url), config?.csrf_token)}
      </main>
    </>
  );
}

function ProfileEditor({ token }: { token: string }) {
  const [profile, setProfile] = useState<Profile>();
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [working, setWorking] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    accountRequest("/profile", {
      signal: controller.signal,
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": token },
      body: JSON.stringify({ timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC" }),
    })
      .then((response) => response.json())
      .then(setProfile)
      .catch((error: Error) => {
        if (!controller.signal.aborted) setError(error.message);
      });
    return () => controller.abort();
  }, [token]);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setWorking(true);
    setError("");
    setNotice("");
    try {
      const response = await accountRequest("/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json", "X-CSRFToken": token },
        body: JSON.stringify(profile),
      });
      setProfile(await response.json());
      setNotice("Profile saved.");
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setWorking(false);
    }
  }

  async function deleteAccount() {
    if (!window.confirm("Permanently delete your Pronunciation Coach account?")) return;
    setWorking(true);
    setError("");
    setNotice("");
    try {
      await accountRequest("/me", { method: "DELETE", headers: { "X-CSRFToken": token } });
      window.location.assign("/");
    } catch (error) {
      setError((error as Error).message);
      setWorking(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="profile-heading">
      <h1 id="profile-heading">Your profile</h1>
      {error && <p className="error" role="alert">{error}</p>}
      {!profile && !error && <p role="status">Loading profile…</p>}
      {profile && (
        <form className="profile-form" onSubmit={(event) => void save(event)}>
          <fieldset disabled={working}>
            <label>Display name<input value={profile.display_name} maxLength={80}
              onChange={(event) => setProfile({ ...profile, display_name: event.target.value })} /></label>
            <label>Weekly goal (practice days)
              <input type="number" min={1} max={7} value={profile.weekly_goal ?? ""}
                onChange={(event) => setProfile({ ...profile,
                  weekly_goal: event.target.value === "" ? null : event.target.valueAsNumber,
                })} />
            </label>
            <details className="preferences">
              <summary>Preferences</summary>
              <label>Time zone<input value={profile.timezone} maxLength={100} required
                placeholder="Europe/Belgrade"
                onInvalid={(event) => { event.currentTarget.closest("details")!.open = true; }}
                onChange={(event) => setProfile({ ...profile, timezone: event.target.value })} /></label>
            </details>
            <button type="submit">Save profile</button>
          </fieldset>
        </form>
      )}
      {notice && <p role="status">{notice}</p>}
      <div className="account-deletion">
        <button className="danger secondary" type="button" disabled={working}
          onClick={() => void deleteAccount()}>Delete account</button>
      </div>
    </section>
  );
}
