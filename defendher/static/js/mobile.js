(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const sosBtn = document.getElementById("mobile-sos-btn");
  const gpsStatus = document.getElementById("gps-status");
  const recentList = document.getElementById("mobile-recent-alerts");

  function getCoords() {
    return new Promise((resolve) => {
      if (!navigator.geolocation) {
        resolve(null);
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => resolve({ latitude: pos.coords.latitude, longitude: pos.coords.longitude }),
        () => resolve(null),
        { timeout: 4500 }
      );
    });
  }

  if (gpsStatus) {
    getCoords().then((c) => {
      gpsStatus.textContent = c
        ? `GPS Locked: ${c.latitude.toFixed(4)}, ${c.longitude.toFixed(4)}`
        : "Using Kochi fallback zone (GPS permission off)";
    });
  }

  if (sosBtn) {
    sosBtn.addEventListener("click", async () => {
      sosBtn.disabled = true;
      sosBtn.textContent = "SENDING...";
      const coords = await getCoords();
      try {
        const res = await fetch("/trigger_user_sos", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: 1,
            details: "User Triggered SOS via Mobile Companion",
            latitude: coords?.latitude,
            longitude: coords?.longitude,
          }),
        });
        const data = await res.json();
        if (res.ok) {
          window.showToast("SOS Alert sent to emergency contacts!", "danger");
          if (recentList && data.alert) {
            const item = document.createElement("div");
            item.className = "dh-feed-item sos";
            item.innerHTML = `<strong>${esc(data.alert.category)}</strong>
              <div class="text-secondary small">${esc(data.alert.location || "")}</div>`;
            recentList.prepend(item);
          }
        } else {
          window.showToast(data.error || "Failed to send SOS", "danger");
        }
      } catch (_) {
        window.showToast("Network error sending SOS", "danger");
      } finally {
        sosBtn.disabled = false;
        sosBtn.textContent = "SOS";
      }
    });
  }

  // Contacts CRUD page handler
  const contactForm = document.getElementById("add-contact-form");
  const contactList = document.getElementById("contacts-list");

  async function reloadContacts() {
    if (!contactList) return;
    const res = await fetch("/api/contacts");
    const data = await res.json();
    const items = data.contacts || [];
    if (items.length === 0) {
      contactList.innerHTML = '<div class="text-secondary text-center py-4">No contacts yet.</div>';
      return;
    }
    contactList.innerHTML = items
      .map(
        (c) => `
      <div class="dh-stat d-flex align-items-center justify-content-between gap-3">
        <div>
          <div class="d-flex align-items-center gap-2">
            <strong>${esc(c.name)}</strong>
            <span class="dh-pill dh-pill-rose">${esc(c.relationship)}</span>
          </div>
          <div class="text-secondary small mt-1">${esc(c.phone)} • ${esc(c.location)}</div>
        </div>
        <div class="d-flex gap-2">
          <a href="tel:${esc(c.phone)}" class="dh-btn dh-btn-sm">Call</a>
          <button class="dh-btn dh-btn-sm" data-delete-contact="${c.id}">Remove</button>
        </div>
      </div>`
      )
      .join("");
  }

  if (contactForm) {
    contactForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(contactForm);
      const payload = {
        name: fd.get("name"),
        phone: fd.get("phone"),
        relationship: fd.get("relationship"),
        location: fd.get("location"),
      };
      const res = await fetch("/api/contacts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        contactForm.reset();
        window.showToast("Emergency contact added.", "ok");
        await reloadContacts();
      } else {
        const err = await res.json();
        window.showToast(err.error || "Could not add contact", "danger");
      }
    });
  }

  if (contactList) {
    contactList.addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-delete-contact]");
      if (!btn) return;
      const id = btn.dataset.deleteContact;
      const res = await fetch(`/api/contacts/${id}`, { method: "DELETE" });
      if (res.ok) {
        window.showToast("Contact removed.", "info");
        await reloadContacts();
      }
    });
  }
})();
