const M = window.MODEL, $ = id => document.getElementById(id);
const predict = (b, s, t) =>
  Math.max(0, b * (M.intercept + M.coef[0]*s + M.coef[1]*s*s + M.coef[2]*Math.abs(t - 24)));

function update() {
  const b = +$("battery").value, s = +$("speed").value, t = +$("temp").value;
  const trip = Math.max(0, +$("trip").value), km = predict(b, s, t);
  $("vb").textContent = b + "%";
  $("vs").textContent = s + " km/h";
  $("vt").textContent = t + " °C";
  $("km").textContent = Math.round(km);

  // Road: the car stops where the battery runs out, the flag marks the destination.
  const scale = Math.max(km, trip, 1);
  $("car").style.left = `calc(${km / scale} * (100% - 34px))`;
  $("flag").style.left = `calc(${trip / scale} * (100% - 34px))`;
  const v = $("verdict");
  const [text, color] = km * 0.85 >= trip ? ["You can make this trip.", "go"]
    : km >= trip ? ["Close to your limit. Plan a charging stop.", "warn"]
    : ["Charge before you leave.", "stop"];
  v.textContent = text;
  v.style.color = `var(--${color})`;

  const max = Math.max(...Array.from({length: 86}, (_, i) => predict(b, i + 15, t)), 1);
  const x = sp => 45 + (sp - 15) / 85 * 540, y = r => 200 - r / max * 175;
  const pts = Array.from({length: 86}, (_, i) => `${x(i + 15)},${y(predict(b, i + 15, t))}`);
  $("chart").innerHTML =
    `<path d="M45 20V200H585" fill="none" stroke="currentColor" opacity=".4"/>
     <polyline points="${pts.join(" ")}" fill="none" stroke="var(--go)" stroke-width="3"/>
     <circle cx="${x(s)}" cy="${y(km)}" r="6"/>
     <text x="0" y="28">${Math.round(max)}</text><text x="28" y="204">0</text>
     <text x="45" y="220">15</text><text x="560" y="220">100</text>
     <text x="270" y="235">Speed (km/h), range (km)</text>`;
}
document.querySelectorAll("input").forEach(i => i.addEventListener("input", update));
$("note").textContent = `Linear Regression trained on synthetic data (test error ${M.mae} km, R² ${M.r2}). ` +
  "An estimate only; do not rely on it for real journeys.";
update();
