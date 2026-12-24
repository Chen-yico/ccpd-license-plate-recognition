const $ = (id) => document.getElementById(id);
const pct = (x) => `${((x || 0) * 100).toFixed(1)}%`;
const num = (x, d = 1) => Number(x || 0).toFixed(d);

let timer = null;
let stream = null;
let busy = false;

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
    legend: { data: ["YOLOv8 端到端 F1", "HOG-SVM 端到端 F1"], textStyle: { color: "#d7e8f4" } },
    grid: { left: 36, right: 12, top: 36, bottom: 64 },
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
    legend: { data: [yolo.display, hog.display], textStyle: { color: "#d7e8f4" }, bottom: 0 },
    radar: {
      indicator: radarKeys.map(([, name]) => ({ name, max: 1 })),
      axisName: { color: "#8eafc3" },
      splitLine: { lineStyle: { color: "rgba(120,180,210,.25)" } },
      splitArea: { areaStyle: { color: ["rgba(8,24,40,.2)", "rgba(8,24,40,.45)"] } },
    },
    series: [{
      type: "radar",
      data: [
        { name: yolo.display, value: radarKeys.map(([k]) => yolo.end2end[k]), areaStyle: { color: "rgba(92,225,255,.18)" }, lineStyle: { color: "#5ce1ff" } },
        { name: hog.display, value: radarKeys.map(([k]) => hog.end2end[k]), areaStyle: { color: "rgba(255,197,106,.16)" }, lineStyle: { color: "#ffc56a" } },
      ],
    }],
  });

  chart("chart-time").setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    grid: { left: 48, right: 12, top: 18, bottom: 28 },
    xAxis: { type: "category", data: ["YOLOv8 训练", "HOG-SVM 训练", "CharCNN 训练", "CornerNet 训练", "YOLOv8 推理", "HOG 推理"], axisLabel: { color: "#8eafc3", fontSize: 10 } },
    yAxis: { type: "value", axisLabel: { color: "#8eafc3" }, splitLine: { lineStyle: { color: "rgba(120,180,210,.15)" } } },
    series: [{
      type: "bar",
      data: [
        { value: data.yolo.train_seconds, itemStyle: { color: "#5ce1ff" } },
        { value: data.hog.train_seconds, itemStyle: { color: "#ffc56a" } },
        { value: data.charcnn.train_seconds, itemStyle: { color: "#5dffa8" } },
        { value: (data.corners && data.corners.train_seconds) || 0, itemStyle: { color: "#c9a6ff" } },
        { value: yolo.infer_ms / 1000, itemStyle: { color: "#7aa7ff" } },
        { value: hog.infer_ms / 1000, itemStyle: { color: "#ff9d6a" } },
      ],
    }],
  });

  const prep = data.preprocess;
  chart("funnel").setOption({
    backgroundColor: "transparent",
    grid: { left: 70, right: 16, top: 8, bottom: 8 },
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
    ["算法", "场景", "检测准确率", "检测精确率", "检测召回率", "检测F1", "端到端准确率", "端到端精确率", "端到端召回率", "端到端F1", "字符准确率", "推理ms"],
  ];
  for (const algo of [yolo, hog]) {
    const blocks = [["全部测试", algo], ["标准场景", algo.by_group.base], ["复杂场景", algo.by_group.complex]];
    for (const [scene, block] of blocks) {
      if (!block) continue;
      rows.push([
        algo.display, scene,
        pct(block.detection.accuracy), pct(block.detection.precision), pct(block.detection.recall), pct(block.detection.f1),
        pct(block.end2end.accuracy), pct(block.end2end.precision), pct(block.end2end.recall), pct(block.end2end.f1),
        pct(block.char_accuracy), num(block.infer_ms),
      ]);
    }
  }
  $("metrics").innerHTML = rows.map((row, i) => {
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
  const res = await fetch(url, { method: "POST", body });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "识别失败");
  return data;
}

async function detectSample(id) {
  if (busy) return;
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
    body.append("algorithm", $("algo").value === "both" ? "yolov8" : $("algo").value);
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
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 }, audio: false });
    $("video").srcObject = stream;
    timer = setInterval(() => {
      const video = $("video");
      if (!video.videoWidth) return;
      const canvas = $("snap");
      canvas.width = 640;
      canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => blob && detectBlob(blob), "image/jpeg", 0.7);
    }, 900);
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
    $("status").textContent = "系统在线";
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
    </button>
  `).join("");
  $("gallery").onclick = (ev) => {
    const btn = ev.target.closest("button");
    if (btn) detectSample(btn.dataset.id);
  };
}

$("pick").onclick = () => $("file").click();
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
