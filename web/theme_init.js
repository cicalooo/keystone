(() => {
  try {
    const valid = ["keystone", "vfd", "eink", "cyanotype", "ironbow", "brutalist", "risograph", "sonar"];
    const saved = localStorage.getItem("keystone_theme");
    if (saved && valid.includes(saved) && saved !== "keystone") {
      document.documentElement.dataset.theme = saved;
    }
  } catch {}
})();
