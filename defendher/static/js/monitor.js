(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const feedEl = document.getElementById("event-feed");
  const countMale = document.getElementById("stat-male");
  const countFemale = document.getElementById("stat-female");
  const countTotal = document.getElementById("stat-total");
  const threatPill = document.getElementById("threat-pill");
  const hudCamera = document.getElementById("hud-camera");
  const hudThreat = document.getElementById("hud-threat");
  const rosterEl = document.getElementById("tracked-roster");
  const sosBanner = document.getElementById("sos-banner");
  const sosBannerText = document.getElementById("sos-banner-text");
  const videoImg = document.getElementById("live-video");
  const pauseBtn = document.getElementById("toggle-stream-btn");
  const manualSosBtn = document.getElementById("manual-sos-btn");

  let streamPaused = false;
  let lastSnapshot = null;

  function getBrowserLocation() {
    return new Promise((resolve) => {
      if (!navigator.geolocation) {
        resolve(null);
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => resolve({ latitude: pos.coords.latitude, longitude: pos.coords.longitude }),
        () => resolve(null),
        { timeout: 4000 }
      );
    });
  }

  function prependFeedItem(title, meta, tone = "info") {
    if (!feedEl) return;
    const placeholder = feedEl.querySelector("[data-placeholder]");
    if (placeholder) placeholder.remove();

    const item = document.createElement("div");
    item.className = `dh-feed-item ${tone}`;
    item.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-1">
        <strong>${esc(title)}</strong>
        <span class="mono text-secondary" style="font-size: 0.72rem">${esc(
          new Date().toLocaleTimeString()
        )}</span>
      </div>
      <div class="text-secondary" style="font-size: 0.8rem">${esc(meta)}</div>
    `;
    feedEl.prepend(item);
    while (feedEl.children.length > 40) {
      feedEl.removeChild(feedEl.lastChild);
    }
  }

  function updateThreatUI(level, sosActive) {
    const label = sosActive
      ? "CRITICAL SOS"
      : level === "elevated"
      ? "ELEVATED RISK"
      : "NORMAL";
    const cls =
      sosActive || level === "critical"
        ? "dh-pill dh-pill-danger"
        : level === "elevated"
        ? "dh-pill dh-pill-warn"
        : "dh-pill dh-pill-ok";

    if (threatPill) {
      threatPill.className = cls;
      threatPill.innerHTML = `<span class="pulse-dot"></span> ${label}`;
    }
    if (hudThreat) {
      hudThreat.textContent = label;
    }
    if (sosBanner) {
      sosBanner.classList.toggle("d-none", !(sosActive || level === "critical"));
    }
  }

  function renderRoster(detections) {
    if (!rosterEl) return;
    if (!detections || detections.length === 0) {
      rosterEl.innerHTML = '<span class="text-secondary small">No active tracks in frame</span>';
      return;
    }
    rosterEl.innerHTML = detections
      .map((d) => {
        const cls =
          d.gender === "Female"
            ? "dh-pill-rose"
            : d.gender === "Male"
            ? "dh-pill-sky"
            : "dh-pill-muted";
        const conf = d.gender_confidence > 0 ? ` ${Math.round(d.gender_confidence * 100)}%` : "";
        return `<span class="dh-pill ${cls} mono">#${esc(d.track_id)} ${esc(d.gender)}${conf}</span>`;
      })
      .join("");
  }

  const evtSource = new EventSource("/events");
  evtSource.onmessage = async function (event) {
    const data = JSON.parse(event.data);
    if (countMale) countMale.textContent = data.male_count ?? 0;
    if (countFemale) countFemale.textContent = data.female_count ?? 0;
    if (countTotal) countTotal.textContent = data.total_persons ?? 0;

    if (hudCamera) {
      const mode = data.camera_active ? "LIVE" : "STANDBY";
      hudCamera.textContent = `${mode} • ${data.fps || 0} FPS`;
    }

    updateThreatUI(data.threat_level, data.sos_triggered);
    renderRoster(data.detections);

    if (data.alerts && data.alerts.length > 0) {
      const latest = data.alerts[0];
      if (sosBannerText) {
        sosBannerText.textContent = `${latest.category}: ${latest.details}`;
      }
      prependFeedItem(`SOS • ${latest.category}`, latest.details, "sos");

      const loc = await getBrowserLocation();
      if (loc && latest.id) {
        fetch("/log_sos_location", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ alert_id: latest.id, location: loc }),
        }).catch(() => {});
      }
    } else {
      const sig = `${data.male_count}-${data.female_count}-${data.threat_level}-${data.camera_active}`;
      if (sig !== lastSnapshot) {
        lastSnapshot = sig;
        const tone = data.threat_level === "elevated" ? "warn" : "info";
        prependFeedItem(
          data.threat_level === "elevated" ? "Elevated Risk" : "Scene Update",
          `Females: ${data.female_count} • Males: ${data.male_count} • Tracked: ${data.total_persons}`,
          tone
        );
      }
    }
  };

  if (pauseBtn && videoImg) {
    pauseBtn.addEventListener("click", () => {
      streamPaused = !streamPaused;
      if (streamPaused) {
        videoImg.dataset.src = videoImg.src;
        videoImg.removeAttribute("src");
        pauseBtn.textContent = "Resume Feed";
      } else {
        videoImg.src = `/video_feed?t=${Date.now()}`;
        pauseBtn.textContent = "Pause Feed";
      }
    });
  }

  if (manualSosBtn) {
    manualSosBtn.addEventListener("click", async () => {
      manualSosBtn.disabled = true;
      const loc = await getBrowserLocation();
      try {
        const resp = await fetch("/trigger_user_sos", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: 1,
            details: "Manual SOS Triggered from Command Monitor",
            latitude: loc?.latitude,
            longitude: loc?.longitude,
          }),
        });
        const res = await resp.json();
        if (resp.ok) {
          prependFeedItem("Manual SOS Triggered", res.alert.location || "Alert dispatched", "sos");
          window.showToast("Emergency SOS alert logged and dispatched.", "danger");
        } else {
          window.showToast(res.error || "Failed to trigger SOS", "danger");
        }
      } catch (err) {
        window.showToast("Network error triggering SOS", "danger");
      } finally {
        manualSosBtn.disabled = false;
      }
    });
  }
})();
