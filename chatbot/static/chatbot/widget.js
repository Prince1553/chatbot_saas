(function () {
  var scriptTag = document.currentScript;
  var docId = scriptTag.getAttribute("data-doc-id");
  var apiBase = scriptTag.getAttribute("data-api-base");

  if (!docId || !apiBase) {
    console.error("[chatbot-widget] missing data-doc-id or data-api-base");
    return;
  }

  // Floating launcher button
  var button = document.createElement("div");
  button.innerHTML = "💬";
  button.style.cssText = [
    "position:fixed", "bottom:20px", "right:20px", "width:56px", "height:56px",
    "border-radius:50%", "background:#2563eb", "color:#fff", "display:flex",
    "align-items:center", "justify-content:center", "font-size:24px",
    "cursor:pointer", "box-shadow:0 4px 12px rgba(0,0,0,0.2)", "z-index:999999",
  ].join(";");

  // Chat iframe (hidden until launcher is clicked)
  var iframe = document.createElement("iframe");
  iframe.src = apiBase + "/widget/" + docId + "/";
  iframe.style.cssText = [
    "position:fixed", "bottom:88px", "right:20px", "width:360px", "height:520px",
    "border:none", "border-radius:12px", "box-shadow:0 8px 30px rgba(0,0,0,0.25)",
    "display:none", "z-index:999999", "background:#fff",
  ].join(";");

  button.addEventListener("click", function () {
    iframe.style.display = iframe.style.display === "none" ? "block" : "none";
  });

  document.body.appendChild(iframe);
  document.body.appendChild(button);
})();
