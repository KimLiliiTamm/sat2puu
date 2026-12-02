// the static site's only change to the page: requests to api/... are answered in the browser by
// static_api.js instead of a server. everything else (tiles, the register, the satellite files,
// the site's own files) goes to the network untouched. loaded as a classic script before app.js.

(function () {
  "use strict";

  window.DEMO_STATIC_SITE = true; // app.js: words for a site without a server

  const realFetch = window.fetch.bind(window);
  const pageFolder = new URL("./", document.baseURI); // the site may live under a sub-path
  const apiPath = new URL("api/", pageFolder).pathname;

  // the module loads at once; requests that come before it is ready wait for it
  const api = import(new URL("static_api.js", pageFolder).href);

  function requestUrl(input) {
    if (typeof input === "string") return new URL(input, document.baseURI);
    if (input instanceof URL) return input;
    return new URL(input.url, document.baseURI); // a Request
  }

  function abortError(signal) {
    // what fetch rejects with: the signal's reason, an AbortError by default
    return signal.reason !== undefined ? signal.reason : new DOMException("The operation was aborted.", "AbortError");
  }

  async function answer(url, init, input) {
    const method = ((init && init.method) || (input instanceof Request ? input.method : "GET")).toUpperCase();
    let body = init && init.body !== undefined ? init.body : null;
    if (body === null && input instanceof Request && method !== "GET") body = await input.text();
    const signal = (init && init.signal) || (input instanceof Request ? input.signal : null);
    const { handle } = await api;
    const reply = await handle({
      method,
      path: url.pathname.slice(url.pathname.startsWith(apiPath) ? apiPath.length : "/api/".length), // "scored/123"
      query: url.searchParams,
      body: body === null ? null : String(body),
      signal,
    });
    return new Response(JSON.stringify(reply.body), {
      status: reply.status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  window.fetch = function (input, init) {
    const url = requestUrl(input);
    const ours = url.origin === location.origin && (url.pathname.startsWith(apiPath) || url.pathname.startsWith("/api/"));
    if (!ours) return realFetch(input, init);

    const signal = (init && init.signal) || (input instanceof Request ? input.signal : null);
    if (signal && signal.aborted) return Promise.reject(abortError(signal));
    const work = answer(url, init, input);
    if (!signal) return work;
    // an abort rejects at once, as fetch does; the answer that comes later is dropped
    return new Promise((resolve, reject) => {
      const onAbort = () => reject(abortError(signal));
      signal.addEventListener("abort", onAbort, { once: true });
      work.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
    });
  };
})();
