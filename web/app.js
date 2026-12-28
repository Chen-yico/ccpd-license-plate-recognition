const $ = (id) => document.getElementById(id);
const pct = (x) => `${((x || 0) * 100).toFixed(1)}%`;
const num = (x, d = 1) => Number(x || 0).toFixed(d);

let timer = null;
let stream = null;
let busy = false;
let lastSample = null;
let lastFile = null;

function tick() {
  $("clock").textContent = new Date().toLocaleString("zh-CN", { hour12: false });
}
tick();
setInterval(tick, 1000);

function kpi(label, value) {
  return `<div class="kpi"><span>${label}</span><b>${value}</b></div>`;
}

function chart(id) {
  return echarts.init($(id), null, { renderer: "canvas" });
}

function renderOverview(data) {
  const source = data.local ? (data.recognizer || "本机评估") : "历史实验（仅供参考）";
  $("source").textContent = `大数据实训 · ${source} · 实测 ${data.evaluated || data.preprocess.splits.test} 张`;
  const yolo = data.algorithms.yolov8_crnn;
  const hog = data.algorithms.hogsvm_crnn;
  const best = yolo.end2end.accuracy >= hog.end2end.accuracy ? yolo : hog;
  const fast = yolo.infer_ms <= hog.infer_ms ? yolo : hog;
  const trainMin = (data.yolo.train_seconds + data.hog.train_seconds + data.charcnn.train_seconds + ((data.corners && data.corners.train_seconds) || 0)) / 60;
  $("kpis").innerHTML = [
    kpi("清洗后样本", data.preprocess.clean),
    kpi("CCPD 子集", Object.keys(data.preprocess.by_subset).length),
    kpi("最佳端到端准确率", pct(best.end2end.accuracy)),
    kpi("最快平均推理", `${num(fast.infer_ms)} ms`),
    kpi("训练总时长", `${num(trainMin)} 分钟`),
  ].join("");

  const subsets = Object.keys(yolo.by_subset);
  const names = subsets.map((k) => yolo.by_subset[k].name.replace("CCPD-", "").split(" ")[0]);
  chart("chart-dataset").setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { data: ["YOLOv8 端到端 F1", "HOG-SVM 端到端 F1"], itemWidth: 12, textStyle: { color: "#d7e8f4", fontSize: 11 } },
    grid: { left: 42, right: 12, top: 44, bottom: 64 },
    xAxis: { type: "category", data: names, axisLabel: { color: "#8eafc3", rotate: 35, fontSize: 10 } },
    yAxis: { type: "value", max: 1, axisLabel: { color: "#8eafc3", formatter: (v) => `${Math.round(v * 100)}%` }, splitLine: { lineStyle: { color: "rgba(120,180,210,.15)" } } },
    series: [
      { name: "YOLOv8 端到端 F1", type: "bar", data: subsets.map((k) => yolo.by_subset[k].end2end.f1), itemStyle: { color: "#5ce1ff" } },
      { name: "HOG-SVM 端到端 F1", type: "bar", data: subsets.map((k) => hog.by_subset[k].end2end.f1), itemStyle: { color: "#ffc56a" } },
    ],
  });

  const radarKeys = [
    ["precision", "精确率"],
    ["recall", "召回率"],
    ["f1", "F1"],
    ["accuracy", "准确率"],
  ];
  chart("chart-radar").setOption({
    backgroundColor: "transparent",
    color: ["#5ce1ff", "#ffc56a"],
    legend: { data: ["YOLOv8", "HOG-SVM"], textStyle: { color: "#d7e8f4" }, bottom: 0 },
    radar: {
      indicator: radarKeys.map(([, name]) => ({ name, max: 1 })),
      center: ["50%", "44%"], radius: "54%", nameGap: 9,
      axisName: { color: "#8eafc3" },
      splitLine: { lineStyle: { color: "rgba(120,180,210,.25)" } },
      splitArea: { areaStyle: { color: ["rgba(8,24,40,.2)", "rgba(8,24,40,.45)"] } },
    },
    series: [{
      type: "radar",
      data: [
        { name: "YOLOv8", value: radarKeys.map(([k]) => yolo.end2end[k]), areaStyle: { color: "rgba(92,225,255,.18)" }, lineStyle: { color: "#5ce1ff" } },
        { name: "HOG-SVM", value: radarKeys.map(([k]) => hog.end2end[k]), areaStyle: { color: "rgba(255,197,106,.16)" }, lineStyle: { color: "#ffc56a" } },
      ],
    }],
  });

  chart("chart-time").setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    grid: { left: 48, right: 12, top: 18, bottom: 28 },
    xAxis: { type: "category", data: ["YOLOv8", "HOG-SVM", data.recognizer || "CharCNN", "CornerNet"], axisLabel: { interval: 0, color: "#8eafc3", fontSize: 10 } },
    yAxis: { type: "value", axisLabel: { color: "#8eafc3" }, splitLine: { lineStyle: { color: "rgba(120,180,210,.15)" } } },
    series: [{
      type: "bar",
      data: [
        { value: data.yolo.train_seconds, itemStyle: { color: "#5ce1ff" } },
        { value: data.hog.train_seconds, itemStyle: { color: "#ffc56a" } },
        { value: data.charcnn.train_seconds, itemStyle: { color: "#5dffa8" } },
        { value: (data.corners && data.corners.train_seconds) || 0, itemStyle: { color: "#c9a6ff" } },
      ],
    }],
  });

  const prep = data.preprocess;
  chart("funnel").setOption({
    backgroundColor: "transparent",
    grid: { left: 82, right: 48, top: 8, bottom: 22 },
    xAxis: { type: "value", axisLabel: { color: "#8eafc3" }, splitLine: { lineStyle: { color: "rgba(120,180,210,.12)" } } },
    yAxis: { type: "category", data: ["训练集+增强", "训练集", "清洗后", "原始样本"], axisLabel: { color: "#8eafc3" } },
    series: [{
      type: "bar",
      data: [prep.splits.train + prep.augmented, prep.splits.train, prep.clean, prep.raw],
      itemStyle: { color: "#5ce1ff" },
      label: { show: true, position: "right", color: "#d7e8f4" },
    }],
  });

  const rows = [
    ["算法", "场景", "整牌准确率", "推理ms", "检测准确率", "检测精确率", "检测召回率", "检测F1", "整牌精确率", "整牌召回率", "整牌F1", "字符匹配率"],
  ];
  for (const algo of [yolo, hog]) {
    const blocks = [["全部测试", algo], ["标准场景", algo.by_group.base], ["复杂场景", algo.by_group.complex]];
    for (const [scene, block] of blocks) {
      if (!block) continue;
      rows.push([
        algo === yolo ? "YOLOv8" : "HOG-SVM", scene, pct(block.end2end.accuracy), num(block.infer_ms),
        pct(block.detection.accuracy), pct(block.detection.precision), pct(block.detection.recall), pct(block.detection.f1),
        pct(block.end2end.precision), pct(block.end2end.recall), pct(block.end2end.f1),
        pct(block.char_accuracy),
      ]);
    }
  }
  table("metrics", rows);
  const years = Object.entries(data.datasets || {});
  const quality = Object.entries(data.enhancement || {});
  $("yellow-panel").hidden = !data.yellow;
  const scenes = data.balanced_scenes;
  $("balanced-panel").hidden = !scenes;
  if (scenes) {
    const groups = [["原 CCPD", "all"], ["非皖牌", "other"], ["模糊", "ccpd_blur"],
      ["低亮度", "dark"], ["过曝过暗", "ccpd_db"], ["新能源", "ccpd_green"],
      ["黄牌", "yellow"], ["CLPD", "clpd"]];
    table("balanced-results", [
      ["场景", "车牌数", "加入前", "加入后", "纠正 / 误改"],
      ...groups.filter(([, key]) => scenes[key]?.total).map(([label, key]) => {
        const s = scenes[key];
        return [label, s.total, pct(s.before / s.total), pct(s.after / s.total), `${s.gained} / ${s.lost}`];
      }),
    ]);
  }
  if (data.yellow) {
    table("yellow-results", [
      ["数据组", "车牌数", "原整牌", "新整牌", "新检出率"],
      ...[["黄牌验证", data.yellow.val], ["黄牌补充", data.yellow.extra]].map(([label, s]) =>
        [label, s.total, pct(s.before / s.total), pct(s.after / s.total), pct(s.det_after / s.total)]),
    ]);
  }
  $("checks").hidden = !years.length && !quality.length;
  $("year-panel").hidden = !years.length && !data.comparison;
  $("upgrade").hidden = !data.comparison;
  const labels = {all: "全部", ccpd_blur: "模糊", ccpd_db: "过曝过暗", dark: "低亮度"};
  if (data.comparison) {
    table("comparison", [
      ["场景", "图片数", "CharCNN", "PlateCNN"],
      ...Object.entries(labels).map(([key, label]) => {
        const s = data.comparison[key];
        return [label, s.images, pct(s.before / s.images), pct(s.after / s.images)];
      }),
    ]);
  }
  $("quality-panel").hidden = !quality.length;
  table("years", [
    ["数据集", "图片数", "YOLOv8", "HOG-SVM"],
    ...years.map(([name, a]) => [name, a.yolov8_crnn.images, pct(a.yolov8_crnn.end2end.accuracy), pct(a.hogsvm_crnn.end2end.accuracy)]),
  ]);
  table("quality", [
    ["场景", "图片数", "原始整牌", "增强整牌", "纠正 / 误改"],
    ...quality.map(([key, s]) => [labels[key] || key, s.images, pct(s.before / s.images), pct(s.after / s.images), `${s.gained} / ${s.lost}`]),
  ]);
}

function table(id, rows) {
  $(id).innerHTML = rows.map((row, i) => {
    const tag = i === 0 ? "th" : "td";
    return `<tr>${row.map((cell) => `<${tag}>${cell}</${tag}>`).join("")}</tr>`;
  }).join("");
}

function showResults(payload) {
  const stage = $("stage");
  stage.classList.toggle("compare", payload.results.length > 1);
  stage.innerHTML = payload.results.map((item) => {
    const plates = item.plates.length
      ? item.plates.map((p) => `<strong>${p.text || "未识别"}</strong> 置信度 ${(p.conf * 100).toFixed(0)}%`).join("<br>")
      : "未检出车牌";
    const gt = item.gt
      ? `<br>标注 ${item.gt} <span class="${item.matched ? "ok" : "bad"}">${item.matched ? "一致" : "不一致"}</span>`
      : "";
    return `<div class="card"><img alt="${item.display}" src="data:image/jpeg;base64,${item.image}"><p>${item.display}<br>${plates}<br>检测 ${num(item.detect_ms)} ms · 识别 ${num(item.recog_ms)} ms · 合计 ${num(item.elapsed_ms)} ms${gt}</p></div>`;
  }).join("");
}

async function postForm(url, body) {
  body.append("enhance", String($("enhance").checked));
  const res = await fetch(url, { method: "POST", body });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "识别失败");
  return data;
}

async function detectSample(id) {
  if (busy) return;
  lastSample = id;
  lastFile = null;
  document.querySelectorAll("#gallery button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  busy = true;
  $("status").textContent = "正在识别样本";
  try {
    const body = new FormData();
    body.append("sample_id", id);
    body.append("algorithm", $("algo").value);
    showResults(await postForm("/api/detect-sample", body));
    $("status").textContent = "样本识别完成";
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    busy = false;
  }
}

async function detectFile(file) {
  if (!file || busy) return;
  lastSample = null;
  lastFile = file;
  document.querySelectorAll("#gallery button").forEach((b) => b.removeAttribute("aria-current"));
  busy = true;
  $("status").textContent = "正在识别图片";
  try {
    const body = new FormData();
    body.append("file", file);
    body.append("algorithm", $("algo").value);
    showResults(await postForm("/api/detect", body));
    $("status").textContent = "图片识别完成";
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    busy = false;
  }
}

async function detectBlob(blob) {
  if (busy) return;
  busy = true;
  try {
    const body = new FormData();
    body.append("file", blob, "frame.jpg");
    body.append("algorithm", $("algo").value);
    showResults(await postForm("/api/detect", body));
    $("status").textContent = "实时识别中";
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    busy = false;
  }
}

function stopCamera() {
  if (timer) clearInterval(timer);
  timer = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").srcObject = null;
}

async function startCamera() {
  stopCamera();
  lastSample = lastFile = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 }, audio: false });
    $("video").srcObject = stream;
    timer = setInterval(() => {
      const video = $("video");
      if (!video.videoWidth || busy) return;
      const canvas = $("snap");
      canvas.width = 640;
      canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => blob && detectBlob(blob), "image/jpeg", 0.7);
    }, 400);
    $("status").textContent = "摄像头已打开";
  } catch (err) {
    $("status").textContent = "无法打开摄像头，可改用上传图片";
  }
}

async function boot() {
  try {
    const res = await fetch("/api/overview");
    if (!res.ok) throw new Error("评估结果尚未生成");
    renderOverview(await res.json());
    const health = await fetch("/api/health").then((r) => r.json());
    $("status").classList.toggle("offline", !health.ok);
    $("status").textContent = health.ok ? (health.corners ? "识别模型已就绪" : "未加载角点模型") : "仅展示统计 · 缺少识别模型";
    if (health.yellow) $("status").textContent = "黄牌与常规车牌模型已就绪";
    if (health.balanced) $("status").textContent = "省份均衡模型已加载";
  } catch (err) {
    $("status").textContent = err.message;
  }

  const previews = await fetch("/api/previews").then((r) => r.json()).catch(() => []);
  $("pairs").innerHTML = previews.map((p, i) => `
    <figure><img src="${p.before}" alt="增强前"><figcaption>增强前 ${i + 1}</figcaption></figure>
    <figure><img src="${p.after}" alt="增强后"><figcaption>增强后 ${i + 1}</figcaption></figure>
  `).join("");

  const samples = await fetch("/api/samples").then((r) => r.json()).catch(() => []);
  $("gallery").innerHTML = samples.map((s) => `
    <button type="button" data-id="${s.id}" title="${s.subset} ${s.text}">
      <img src="/api/image/${s.id}" alt="${s.subset}">
      ${s.subset.split(" ").pop()}
    </button>
  `).join("");
  if (!samples.length) {
    $("gallery").textContent = "未安装 CCPD 原图，可上传自己的图片或使用摄像头识别。";
  }
  $("gallery").onclick = (ev) => {
    const btn = ev.target.closest("button");
    if (btn) detectSample(btn.dataset.id);
  };
}

$("pick").onclick = () => $("file").click();
$("enhance").onchange = $("algo").onchange = () => {
  if (stream || busy) return;
  if (lastSample) detectSample(lastSample);
  else if (lastFile) detectFile(lastFile);
};
$("file").onchange = () => detectFile($("file").files[0]);
$("cam").onclick = startCamera;
$("stop").onclick = () => { stopCamera(); $("status").textContent = "已停止实时识别"; };
boot();
window.addEventListener("resize", () => {
  ["chart-dataset", "chart-radar", "chart-time", "funnel"].forEach((id) => {
    const inst = echarts.getInstanceByDom($(id));
    if (inst) inst.resize();
  });
});
