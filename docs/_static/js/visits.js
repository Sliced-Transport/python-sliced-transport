// SPDX-License-Identifier: MIT
(function () {
  "use strict";
  const ID = "G-J8WYYR47BE";
  const HOST = "sliced-transport.github.io";
  const KEY = "pst-visits";

  function choice() {
    try { return localStorage.getItem(KEY); } catch (error) { return "no"; }
  }

  function save(value) {
    try { localStorage.setItem(KEY, value); } catch (error) { return; }
  }

  function count() {
    window["ga-disable-" + ID] = false;
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.gtag("js", new Date());
    window.gtag("config", ID, { allow_google_signals: false, allow_ad_personalization_signals: false });
    const script = document.createElement("script");
    script.async = true;
    script.src = "https://www.googletagmanager.com/gtag/js?id=" + ID;
    document.head.appendChild(script);
  }

  function forget() {
    window["ga-disable-" + ID] = true;
    for (const part of document.cookie.split(";")) {
      const name = part.split("=")[0].trim();
      if (name.startsWith("_ga")) {
        document.cookie = name + "=; Max-Age=0; path=/";
        document.cookie = name + "=; Max-Age=0; path=/; domain=" + location.hostname;
      }
    }
  }

  function ask(privacy) {
    if (document.querySelector(".visits-notice")) { return; }
    const box = document.createElement("section");
    box.className = "visits-notice";
    box.setAttribute("aria-label", "Cookies");
    const text = document.createElement("p");
    text.append("May this website count your visit with Google Analytics? It uses cookies. ");
    const link = document.createElement("a");
    link.href = privacy;
    link.textContent = "Details";
    text.append(link);
    box.append(text);
    for (const [label, value] of [["No", "no"], ["Yes", "yes"]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.addEventListener("click", function () {
        save(value);
        box.remove();
        if (value === "yes") { count(); } else { forget(); }
      });
      box.append(button);
    }
    document.body.append(box);
  }

  document.addEventListener("DOMContentLoaded", function () {
    if (!ID || location.hostname !== HOST) { return; }
    const root = document.documentElement.dataset.content_root || "./";
    const privacy = root + "privacy.html";
    const place = document.querySelector("#change-your-choice");
    if (place) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "visits-change";
      button.textContent = "Change your choice";
      button.addEventListener("click", function () { ask(privacy); });
      place.append(button);
    }
    if (navigator.globalPrivacyControl || navigator.doNotTrack === "1") { return; }
    if (choice() === "yes") { count(); } else if (choice() === null) { ask(privacy); }
  });
})();
