const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const paths = {
  plus: "M5 12h14M12 5v14",
  chat: "M21 12a9 9 0 1 0-17 4L3 21l5-1a9 9 0 0 0 13-8Z",
  compare: "M4 20V10h5v10zM15 20V4h5v16z",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  clock: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2",
  monitor: "M2 4h20v13H2zM12 17v4M8 21h8",
  cube: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  down: "m6 9 6 6 6-6",
  controls:
    "M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  attach:
    "M20 11 11 20A6 6 0 0 1 3 12L13 2a4 4 0 0 1 6 6L9 18a2 2 0 0 1-3-3l9-9",
  layers: "M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5",
  bolt: "M14 2 4 14h7l-1 8 10-12h-7z",
  up: "M12 20V4M5 11l7-7 7 7",
  stop: "M6 6h12v12H6z",
  spark: "M10 3Q10 12 2 13q8 1 8 9 1-8 9-9-8-1-9-10M19 2v6m-3-3h6",
  code: "m7 6-6 6 6 6m10-12 6 6-6 6M14 4l-4 16",
  play: "M6 3v18l15-9z",
  x: "M5 5l14 14M19 5 5 19",
  menu: "M3 6h18M3 12h18M3 18h18",
  trash: "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
};
function icon(name) {
  return (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>'
  );
}
document
  .querySelectorAll("[data-i]")
  .forEach((i) => (i.innerHTML = icon(i.dataset.i)));

// A mesh of sampled curves, rendered locally at high resolution.
const ctx = $("art").getContext("2d");
for (let j = 0; j < 54; j++) {
  const v = j / 53;
  for (let k = 0; k <= 304; k++) {
    const u = k / 304,
      x = u * 1800,
      t = u * 2 - 1,
      fade = Math.exp(-5 * t * t);
    const y =
      218 +
      (v - 0.5) * 80 +
      fade *
        (124 * Math.sin(t * 8.2 - v * 3 + 1.9) +
          42 * Math.sin(t * 11 + v * 3.7) +
          16 * Math.cos(t * 4 + v * 6));
    const alpha = Math.pow(Math.sin(u * Math.PI), 1.95) * (0.34 + 0.61 * v);
    ctx.fillStyle =
      "hsla(" +
      (204 + 32 * u + 9 * v) +
      ",98%," +
      (47 + 13 * (1 - v)) +
      "%," +
      alpha +
      ")";
    ctx.beginPath();
    ctx.arc(x, y, 1.5 + 0.85 * v, 0, Math.PI * 2);
    ctx.fill();
  }
}
let state,
  abort,
  photo,
  chat = { turns: [] },
  timer;
let chats = JSON.parse(localStorage.getItem("smol-chats") || "[]");
function notify(msg) {
  $("notice").textContent = msg;
  $("notice").hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => ($("notice").hidden = true), 6500);
}
function showGuide() {
  const m = $("model").value;
  $("repo").textContent =
    state.models[m].repo +
    (m === "mini" ? " · approximately 20 GB" : " · 4-bit");
  $("command").textContent = "uv run smol setup --model " + m;
  $("guide").showModal();
}
async function api(path, body) {
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!res.ok) {
    const error = await res.json();
    throw Error(error.detail?.[0]?.msg || error.detail || res.statusText);
  }
  return res;
}
function options() {
  const model = $("model").value,
    mini = model === "mini",
    info = state.models[model];
  $("mode").disabled = $("effort").disabled = !mini;
  if (!mini) {
    $("effort").value = "none";
    $("mode").value = "stock";
  }
  $("mode").options[1].disabled = $("candidate").options[1].disabled =
    !state.metal;
  const previous = $("adapter").value;
  $("adapter").replaceChildren(
    new Option("No LoRA", ""),
    ...info.adapters.map((a) => new Option(a, a)),
  );
  if (info.adapters.includes(previous)) $("adapter").value = previous;
  $("adapterHelp").textContent =
    "Add trusted MLX-VLM adapter folders to .smol/adapters/" +
    model +
    "/ and refresh.";
  $("setup").textContent = info.ready ? "Weights installed" : "Setup guide";
  $("prompt").placeholder =
    "Message " + $("model").selectedOptions[0].text + "…";
  syncControls();
}
function syncControls() {
  $("adapterName").textContent = $("adapter").value || "No LoRA";
  $("currentMode").textContent = $("mode").selectedOptions[0].text;
  $("compareInfo").textContent =
    "Mini adapter · " +
    (($("model").value === "mini" && $("adapter").value) || "None") +
    " · Reasoning off";
}
async function refresh() {
  state = await (await api("status")).json();
  $("machine").textContent = state.device;
  $("version").textContent =
    "MLX " + state.mlx + " · " + (state.metal ? "Metal" : "CPU");
  $("baseline").textContent = state.metal
    ? "Stock MLX-VLM vs. fused Metal · BF16"
    : "MLX eager vs. stock MLX-VLM · CPU · FP32";
  $("guard").textContent = state.metal
    ? "Before use, the kernel must match upstream in FP32, FP16 and BF16."
    : "Metal is unavailable on this host. Compare eager MLX with upstream MLX-VLM on CPU instead.";
  $("source").textContent = state.source;
  options();
}
function controls() {
  $("controls").showModal();
}
$("device").onclick = $("setup").onclick = showGuide;
$("refresh").onclick = async () => {
  await refresh();
  $("guide").close();
  notify(
    state.models[$("model").value].ready
      ? "Weights found"
      : "Weights still missing",
  );
};
$("settings").onclick =
  $("modeBtn").onclick =
  $("adapterBtn").onclick =
    controls;
$("mode").onchange = $("adapter").onchange = syncControls;
$("unload").onclick = async () => {
  await api("unload", {});
  $("controls").close();
  notify("Model unloaded");
};
document
  .querySelectorAll(".close")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("menu").onclick = () => document.body.classList.add("open");
$("shade").onclick = () => document.body.classList.remove("open");
document.querySelector("nav").onclick = $("shade").onclick;
function route() {
  const page = ["chat", "compare", "kernels", "experiments"].includes(
    location.hash.slice(1),
  )
    ? location.hash.slice(1)
    : "chat";
  document
    .querySelectorAll("main section")
    .forEach((s) => (s.hidden = s.id !== page));
  document
    .querySelectorAll("nav a")
    .forEach((a) => a.classList.toggle("active", a.hash === "#" + page));
  $("selector").hidden = $("setup").hidden = page !== "chat";
  $("section").textContent = page === "chat" ? "" : "Inference lab";
  if (page === "experiments") historyView();
  $("shade").onclick();
}
window.onhashchange = route;
function drawRecent() {
  $("recent").replaceChildren();
  if (!chats.length) $("recent").append(el("p", "No conversations yet"));
  for (const c of chats) {
    const b = el("button", c.turns[0].content);
    b.onclick = () => {
      if (abort) return;
      removePhoto();
      $("prompt").value = "";
      chat = c;
      $("model").value = c.model;
      options();
      renderChat();
      location.hash = "chat";
      $("shade").onclick();
    };
    $("recent").append(b);
  }
}
function bubble(t) {
  const b = el("div", null, "msg " + t.role);
  if (t.image) {
    const im = el("img");
    im.src = t.image;
    b.append(im);
  }
  b.append(el("span", t.content));
  if (t.stats) b.append(el("small", t.stats));
  $("thread").append(b);
  return b;
}
function renderChat() {
  const empty = !chat.turns.length;
  $("welcome").hidden = $("suggestions").hidden = !empty;
  $("thread").hidden = empty;
  $("thread").replaceChildren();
  chat.turns.forEach(bubble);
  $("thread").scrollTop = $("thread").scrollHeight;
}
function reset() {
  if (abort) return;
  chat = { turns: [] };
  $("prompt").value = "";
  removePhoto();
  renderChat();
  location.hash = "chat";
  $("shade").onclick();
  $("prompt").focus();
}
$("model").onchange = () => {
  $("adapter").value = "";
  options();
  reset();
};
$("new").onclick = reset;
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "k") {
    e.preventDefault();
    reset();
  }
});
$("clear").onclick = () => {
  if (!abort && confirm("Clear chats on this browser?")) {
    chats = [];
    localStorage.removeItem("smol-chats");
    drawRecent();
    reset();
  }
};
document.querySelectorAll("[data-prompt]").forEach(
  (b) =>
    (b.onclick = () => {
      $("prompt").value = b.dataset.prompt;
      $("prompt").focus();
    }),
);
$("attach").onclick = () => $("image").click();
function removePhoto() {
  photo = null;
  $("image").value = "";
  $("preview").hidden = true;
}
$("preview").onclick = removePhoto;
$("image").onchange = () => {
  const file = $("image").files[0];
  if (!file) return;
  if (chat.turns.some((t) => t.image) || file.size > 4 * 1024 * 1024) {
    notify("One image up to 4 MB per chat");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    photo = reader.result;
    const im = el("img");
    im.src = photo;
    $("preview").replaceChildren(im, "×");
    $("preview").hidden = false;
  };
  reader.readAsDataURL(file);
};
$("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!abort) $("composer").requestSubmit();
  }
};
function busy(active) {
  for (const id of [
    "model",
    "prompt",
    "new",
    "attach",
    "modeBtn",
    "settings",
    "adapterBtn",
  ])
    $(id).disabled = active;
  $("send").firstElementChild.innerHTML = icon(active ? "stop" : "up");
  $("send").ariaLabel = active ? "Stop generation" : "Send message";
}
$("composer").onsubmit = async (e) => {
  e.preventDefault();
  if (abort) {
    abort.abort();
    return;
  }
  const content = $("prompt").value.trim(),
    model = $("model").value;
  if (!content) {
    $("prompt").focus();
    return;
  }
  if (!state.models[model].ready) {
    showGuide();
    return;
  }
  const user = { role: "user", content, image: photo },
    assistant = { role: "assistant", content: "" };
  const messages = [...chat.turns, user].map(({ role, content, image }) => ({
    role,
    content,
    image,
  }));
  abort = new AbortController();
  busy(true);
  chat = { ...chat, model, turns: [...chat.turns, user] };
  renderChat();
  const answer = bubble(assistant),
    text = answer.querySelector("span"),
    info = el("small", "Preparing model…");
  answer.append(info);
  $("prompt").value = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      signal: abort.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages,
        model,
        adapter: $("adapter").value,
        effort: $("effort").value,
        mode: $("mode").value,
        max_tokens: +$("tokens").value,
      }),
    });
    if (!res.ok)
      throw Error(
        (await res.json()).detail?.[0]?.msg || "Check inference settings.",
      );
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw Error(event.error);
        const m = event.metrics;
        if (m) {
          assistant.stats = info.textContent =
            m.tokens +
            " tokens · " +
            m.decode.toFixed(1) +
            " tok/s · " +
            m.first_ms.toFixed(0) +
            " ms first token · " +
            m.peak_gb.toFixed(2) +
            " GB peak";
        } else {
          assistant.content += event.text;
          text.textContent = assistant.content;
          info.textContent = event.tps.toFixed(1) + " tok/s";
        }
        $("thread").scrollTop = $("thread").scrollHeight;
      }
    }
    if (!assistant.stats) throw Error("The response stream ended early.");
    if (!assistant.content.trim())
      throw Error(
        "Empty response. Try another prompt or a higher token limit.",
      );
    chat.turns.push(assistant);
    chat.id ??= Date.now();
    removePhoto();
    chats = [chat, ...chats.filter((c) => c.id !== chat.id)].slice(0, 20);
    drawRecent();
    try {
      localStorage.setItem(
        "smol-chats",
        JSON.stringify(chats.filter((c) => !c.turns.some((t) => t.image))),
      );
    } catch {
      notify("Browser storage full. Chat retained in memory only.");
    }
  } catch (error) {
    chat.turns.pop();
    $("prompt").value = content;
    renderChat();
    notify(error.name === "AbortError" ? "Generation stopped" : error.message);
  } finally {
    abort = null;
    busy(false);
    $("prompt").focus();
  }
};
function choose(full) {
  $("fullConfig").hidden = !full;
  $("microConfig").hidden = full;
  $("full").classList.toggle("active", full);
  $("micro").classList.toggle("active", !full);
  $("results").replaceChildren();
}
$("full").onclick = () => choose(true);
$("micro").onclick = () => choose(false);
$("goCompare").onclick = $("testKernel").onclick = () => {
  $("guide").close();
  choose(false);
  location.hash = "compare";
};
function median(list) {
  const sorted = list.toSorted((a, b) => a - b),
    n = sorted.length;
  return (sorted[Math.floor(n / 2)] + sorted[Math.floor((n - 1) / 2)]) / 2;
}
function resultCard(r, open = false) {
  const card = el("details", null, "panel");
  card.open = open;
  const title = el(
    "summary",
    r.title +
      " · " +
      (r.speedup ? r.speedup.toFixed(2) + "×" : "Outputs differ"),
  );
  title.append(el("small", new Date(r.created).toLocaleString()));
  const times = Object.values(r.samples).map(median);
  card.append(title, el("p", r.device + " · Median latency · Lower is better"));
  Object.keys(r.samples).forEach((name, i) => {
    const line = el("div", null, "row");
    line.append(el("b", name), el("span", times[i].toFixed(2) + " " + r.unit));
    const bar = el("div", null, "bar" + (i ? " second" : ""));
    bar.style.width = (times[i] / Math.max(...times)) * 100 + "%";
    card.append(line, bar);
    if (r.metrics) {
      const stat = (k) => median(r.metrics[name].map((m) => m[k])).toFixed(2);
      card.append(
        el(
          "p",
          stat("decode") +
            " tok/s · " +
            stat("first_ms") +
            " ms first token · " +
            stat("peak_gb") +
            " GB peak",
        ),
      );
    }
  });
  card.append(
    el(
      "p",
      r.shape
        ? r.shape.join(" × ") +
            " · " +
            r.dtype +
            " · Max absolute error " +
            r.max_error
        : r.matched
          ? "Identical token IDs"
          : "Token IDs differ. Speedup withheld.",
    ),
  );
  const raw = el("details");
  raw.append(
    el("summary", "Raw measurements"),
    el("pre", JSON.stringify(r, null, 2)),
  );
  const link = el("a", "Export JSON", "btn");
  link.href =
    "data:application/json;charset=utf-8," +
    encodeURIComponent(JSON.stringify(r, null, 2));
  link.download = "smol-" + r.id + ".json";
  card.append(raw, link);
  if (r.shape) {
    const b = el("button", "Reuse settings");
    b.onclick = () => {
      choose(false);
      $("rows").value = r.shape[0];
      $("width").value = r.shape[1];
      $("reps").value = Object.values(r.samples)[0].length;
      location.hash = "compare";
    };
    card.append(b);
  }
  return card;
}
async function historyView() {
  const data = await (await api("runs")).json();
  $("history").replaceChildren(...data.map((r) => resultCard(r)));
  if (!data.length) {
    const a = el("a", "Run your first comparison", "primary");
    a.href = "#compare";
    $("history").append(a);
  }
}
$("run").onclick = async () => {
  const kernel = $("fullConfig").hidden;
  const config = kernel
    ? {
        kind: "kernel",
        rows: +$("rows").value,
        width: +$("width").value,
        repeats: +$("reps").value,
      }
    : {
        kind: "inference",
        repeats: 3,
        request: {
          model: "mini",
          mode: $("candidate").value,
          max_tokens: 128,
          adapter: $("model").value === "mini" ? $("adapter").value : "",
          messages: [{ role: "user", content: $("question").value }],
        },
      };
  const button = $("run");
  button.disabled = $("micro").disabled = $("full").disabled = true;
  const label = button.innerHTML;
  button.textContent = "Running…";
  $("results").replaceChildren();
  try {
    const result = await (await api("bench", config)).json();
    const card = resultCard(result, true);
    $("results").append(card);
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    if (location.hash === "#experiments") historyView();
  } catch (error) {
    $("results").append(el("p", error.message));
  } finally {
    button.disabled = $("micro").disabled = $("full").disabled = false;
    button.innerHTML = label;
  }
};
window.onunhandledrejection = (e) => notify(e.reason.message);
await refresh();
drawRecent();
route();
