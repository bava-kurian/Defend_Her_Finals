(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  let activeCategory = "all";
  let activeStatus = "all";
  let chart = null;
  let map = null;
  let markerLayer = null;

  const tbody = document.getElementById("alerts-tbody");
  const kpiTotal = document.getElementById("kpi-total");
  const kpiActive = document.getElementById("kpi-active");
  const kpiCritical = document.getElementById("kpi-critical");
  const kpiResolved = document.getElementById("kpi-resolved");

  function categoryBadge(cat) {
    if (cat === "SOS Gesture" || cat === "Armed Threat" || cat === "User SOS") {
      return `<span class="dh-pill dh-pill-danger">${esc(cat)}</span>`;
    }
    if (cat === "Lone Woman Risk") {
      return `<span class="dh-pill dh-pill-warn">${esc(cat)}</span>`;
    }
    return `<span class="dh-pill dh-pill-muted">${esc(cat)}</span>`;
  }

  function statusBadge(st) {
    if (st === "resolved") return '<span class="dh-pill dh-pill-ok">Resolved</span>';
    if (st === "acknowledged") return '<span class="dh-pill dh-pill-sky">Acknowledged</span>';
    return '<span class="dh-pill dh-pill-danger">Active</span>';
  }

  function initChart(initialSummary) {
    const canvas = document.getElementById("sosDoughnut");
    if (!canvas || typeof Chart === "undefined") return;
    const cats = initialSummary.by_category || {};
    chart = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: ["SOS Gesture", "Lone Woman Risk", "Armed Threat", "User SOS", "Other"],
        datasets: [
          {
            data: [
              cats["SOS Gesture"] || 0,
              cats["Lone Woman Risk"] || 0,
              cats["Armed Threat"] || 0,
              cats["User SOS"] || 0,
              cats["Other"] || 0,
            ],
            backgroundColor: ["#ef4444", "#f59e0b", "#a855f7", "#38bdf8", "#64748b"],
            borderColor: "#121722",
            borderWidth: 3,
          },
        ],
      },
      options: {
        responsive: true,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#cbd5e1", boxWidth: 12, padding: 14 },
          },
        },
      },
    });
  }

  function updateChart(summary) {
    if (!chart || !summary) return;
    const cats = summary.by_category || {};
    chart.data.datasets[0].data = [
      cats["SOS Gesture"] || 0,
      cats["Lone Woman Risk"] || 0,
      cats["Armed Threat"] || 0,
      cats["User SOS"] || 0,
      cats["Other"] || 0,
    ];
    chart.update("none");
  }

  function initMap() {
    const el = document.getElementById("dashboard-map");
    if (!el || typeof L === "undefined") return;
    map = L.map(el).setView([9.96, 76.28], 12);
    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      maxZoom: 19,
    }).addTo(map);
    markerLayer = L.layerGroup().addTo(map);
  }

  async function refreshHotspots() {
    if (!map || !markerLayer) return;
    try {
      const res = await fetch("/api/hotspots");
      const data = await res.json();
      markerLayer.clearLayers();
      const bounds = [];
      (data.points || []).forEach((pt) => {
        const color =
          pt.severity === "critical" ? "#ef4444" : pt.severity === "high" ? "#f59e0b" : "#38bdf8";
        const marker = L.circleMarker([pt.latitude, pt.longitude], {
          radius: 7,
          color,
          fillColor: color,
          fillOpacity: 0.72,
          weight: 2,
        });
        marker.bindPopup(
          `<strong>${esc(pt.category)}</strong><br/>${esc(pt.details)}<br/><small>${esc(
            pt.timestamp
          )}</small>`
        );
        marker.addTo(markerLayer);
        bounds.push([pt.latitude, pt.longitude]);
      });
      if (bounds.length > 0 && !map._dhFitted) {
        map.fitBounds(bounds, { padding: [28, 28], maxZoom: 14 });
        map._dhFitted = true;
      }
    } catch (_) {}
  }

  function renderRows(alerts) {
    if (!tbody) return;
    if (!alerts || alerts.length === 0) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="text-center text-secondary py-4">No alerts match the current filter.</td></tr>';
      return;
    }
    tbody.innerHTML = alerts
      .map(
        (a) => `
      <tr>
        <td class="mono text-secondary" style="font-size: 0.78rem">${esc(a.timestamp)}</td>
        <td>${categoryBadge(a.category)}</td>
        <td>${esc(a.details)}</td>
        <td class="mono text-secondary" style="font-size: 0.78rem">${esc(
          a.location || "Unavailable"
        )}</td>
        <td>${statusBadge(a.status)}</td>
        <td class="text-end">
          <div class="d-inline-flex gap-1">
            ${
              a.status === "active"
                ? `<button class="dh-btn dh-btn-sm" data-action="acknowledged" data-id="${a.id}">Ack</button>`
                : ""
            }
            ${
              a.status !== "resolved"
                ? `<button class="dh-btn dh-btn-sm" data-action="resolved" data-id="${a.id}">Resolve</button>`
                : ""
            }
          </div>
        </td>
      </tr>`
      )
      .join("");
  }

  async function refreshAlerts() {
    try {
      const qs = new URLSearchParams({
        category: activeCategory,
        status: activeStatus,
        limit: "100",
      });
      const res = await fetch(`/api/alerts?${qs.toString()}`);
      const data = await res.json();
      renderRows(data.alerts);
      if (data.summary) {
        const s = data.summary;
        const cats = s.by_category || {};
        const st = s.by_status || {};
        if (kpiTotal) kpiTotal.textContent = s.total ?? 0;
        if (kpiActive) kpiActive.textContent = st.active ?? 0;
        if (kpiCritical)
          kpiCritical.textContent =
            (cats["SOS Gesture"] || 0) + (cats["Armed Threat"] || 0) + (cats["User SOS"] || 0);
        if (kpiResolved) kpiResolved.textContent = (st.acknowledged || 0) + (st.resolved || 0);
        updateChart(s);
      }
    } catch (_) {}
  }

  document.querySelectorAll("[data-filter-category]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("[data-filter-category]")
        .forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeCategory = btn.dataset.filterCategory;
      refreshAlerts();
    });
  });

  document.querySelectorAll("[data-filter-status]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("[data-filter-status]")
        .forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeStatus = btn.dataset.filterStatus;
      refreshAlerts();
    });
  });

  if (tbody) {
    tbody.addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const id = btn.dataset.id;
      const status = btn.dataset.action;
      btn.disabled = true;
      try {
        const res = await fetch(`/api/alerts/${id}/status`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status }),
        });
        if (res.ok) {
          window.showToast(`Alert #${id} marked ${status}.`, "ok");
          await refreshAlerts();
        }
      } finally {
        btn.disabled = false;
      }
    });
  }

  if (window.__INITIAL_SUMMARY__) {
    initChart(window.__INITIAL_SUMMARY__);
  }
  initMap();
  refreshHotspots();
  setInterval(() => {
    refreshAlerts();
    refreshHotspots();
  }, 5000);
})();
