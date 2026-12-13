import { createRoot } from "react-dom/client";
import { Account } from "./account";
import { History } from "./history";
import { PracticeHome } from "./home";
import { Library, LibraryText } from "./library";
import { Practice } from "./practice";
import { Progress } from "./progress";
import "./style.css";

const root = document.getElementById("root");
if (!root) throw new Error("App root is missing");
const path = window.location.pathname;
const libraryPath = /^\/library(?:\/([a-z0-9-]+))?\/?$/.exec(path);
const unitPath = /^\/practice\/units\/([1-9][0-9]*)\/?$/.exec(path);
const page = /^\/profile\/?$/.test(path) ? "profile" : libraryPath ? "library"
  : /^\/history\/?$/.test(path) ? "history" : /^\/progress\/?$/.test(path) ? "progress" : "practice";

createRoot(root).render(
  <Account page={page}>
    {(signedIn, canSignIn, csrfToken) => <>
      {page === "practice" && (unitPath
        ? <Practice unitId={Number(unitPath[1])} signedIn={signedIn} canSignIn={canSignIn} csrfToken={csrfToken} />
        : <PracticeHome signedIn={signedIn} canSignIn={canSignIn} csrfToken={csrfToken} />)}
      {page === "history" && <History />}
      {page === "progress" && <Progress />}
      {libraryPath && (libraryPath[1] ? <LibraryText slug={libraryPath[1]} /> : <Library />)}
    </>}
  </Account>,
);
