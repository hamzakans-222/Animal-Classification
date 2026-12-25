const imageInput = document.querySelector("#imageInput");
const dropZone = document.querySelector("#dropZone");
const browseButton = document.querySelector("#browseButton");
const previewPanel = document.querySelector("#previewPanel");
const imagePreview = document.querySelector("#imagePreview");
const fileName = document.querySelector("#fileName");
const fileSize = document.querySelector("#fileSize");
const removeButton = document.querySelector("#removeButton");
const classifyButton = document.querySelector("#classifyButton");
const resultCard = document.querySelector("#resultCard");
const emptyState = document.querySelector("#emptyState");
const loadingState = document.querySelector("#loadingState");
const predictionState = document.querySelector("#predictionState");
const errorMessage = document.querySelector("#errorMessage");
const selectedTypes = new Set(["jpg", "jpeg", "png", "webp", "bmp"]);
const maxBytes = 12 * 1024 * 1024;

let selectedFile = null;
let previewUrl = null;

function formatFileSize(bytes) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} Ko`
    : `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

function resetResult() {
  emptyState.hidden = false;
  loadingState.hidden = true;
  predictionState.hidden = true;
  errorMessage.hidden = true;
  resultCard.setAttribute("aria-busy", "false");
}

function showError(message) {
  emptyState.hidden = true;
  loadingState.hidden = true;
  predictionState.hidden = true;
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  resultCard.setAttribute("aria-busy", "false");
}

function selectFile(file) {
  if (!file) return;

  const extension = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
  if (!selectedTypes.has(extension)) {
    showError("Ce format n'est pas pris en charge. Choisissez une image JPG, PNG, WEBP ou BMP.");
    return;
  }
  if (file.size > maxBytes) {
    showError("Cette image dépasse la limite de 12 Mo.");
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = formatFileSize(file.size);
  dropZone.hidden = true;
  previewPanel.hidden = false;
  classifyButton.disabled = false;
  classifyButton.classList.remove("is-loading");
  classifyButton.querySelector("span").textContent = "Classifier l'image";
  resetResult();
}

function clearImage() {
  selectedFile = null;
  imageInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  imagePreview.removeAttribute("src");
  previewPanel.hidden = true;
  dropZone.hidden = false;
  classifyButton.disabled = true;
  resetResult();
}

function addAlternative(item) {
  const row = document.createElement("div");
  row.className = "alternative-row";

  const name = document.createElement("span");
  name.className = "alternative-name";
  name.textContent = item.class_name;

  const score = document.createElement("span");
  score.className = "alternative-score";
  score.textContent = `${item.score.toFixed(1)} %`;

  row.append(name, score);
  return row;
}

imageInput.addEventListener("change", (event) => selectFile(event.target.files[0]));
browseButton.addEventListener("click", (event) => {
  event.stopPropagation();
  imageInput.click();
});
dropZone.addEventListener("click", () => imageInput.click());
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    imageInput.click();
  }
});
removeButton.addEventListener("click", clearImage);

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
}
dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

classifyButton.addEventListener("click", async () => {
  if (!selectedFile) return;

  const formData = new FormData();
  formData.append("image", selectedFile);
  classifyButton.disabled = true;
  classifyButton.classList.add("is-loading");
  classifyButton.querySelector("span").textContent = "Analyse en cours…";
  emptyState.hidden = true;
  predictionState.hidden = true;
  errorMessage.hidden = true;
  loadingState.hidden = false;
  resultCard.setAttribute("aria-busy", "true");

  try {
    const response = await fetch("/predict", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "La classification a échoué.");

    document.querySelector("#predictionName").textContent = data.prediction.class_name;
    document.querySelector("#predictionScore").textContent = `${data.prediction.score.toFixed(1)} %`;
    document.querySelector("#scoreBar").style.width = `${Math.max(0, Math.min(100, data.prediction.score))}%`;

    const alternatives = document.querySelector("#alternativesList");
    alternatives.replaceChildren(...(data.alternatives || []).map(addAlternative));
    document.querySelector("#alternativesBlock").hidden = !data.alternatives?.length;
    loadingState.hidden = true;
    predictionState.hidden = false;
  } catch (error) {
    showError(error instanceof TypeError
      ? "Impossible de joindre le serveur. Vérifiez que app.py est lancé puis réessayez."
      : error.message);
  } finally {
    classifyButton.disabled = false;
    classifyButton.classList.remove("is-loading");
    classifyButton.querySelector("span").textContent = "Classifier l'image";
    resultCard.setAttribute("aria-busy", "false");
  }
});

window.addEventListener("beforeunload", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});
