const API_BASE = "http://localhost:8000";
const THREAD_ID = "browser-session-1";

const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const inputEl = document.getElementById("user-input");

const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const fileList = document.getElementById("file-list");

function addMessage(text, role) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.textContent = text;
  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return el;
}

// ---- Upload handling ----
uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  uploadStatus.textContent = "Ingesting...";
  uploadStatus.style.color = "#9ca3af";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(`${API_BASE}/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (data.error) {
      uploadStatus.textContent = `Error: ${data.error}`;
      uploadStatus.style.color = "#f87171";
      return;
    }

    uploadStatus.textContent = `Added ${data.chunks_added} chunks`;
    uploadStatus.style.color = "#6ee7b7";

    const li = document.createElement("li");
    li.textContent = `${data.filename} (${data.chunks_added} chunks)`;
    fileList.appendChild(li);

    fileInput.value = "";
  } catch (err) {
    uploadStatus.textContent = `Error: ${err.message}`;
    uploadStatus.style.color = "#f87171";
  }
});

// ---- Chat handling (same SSE pattern as before) ----
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const userText = inputEl.value.trim();
  if (!userText) return;

  addMessage(userText, "user");
  inputEl.value = "";
  inputEl.disabled = true;

  const assistantEl = addMessage("", "assistant");

  try {
    const response = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: userText, thread_id: THREAD_ID }),
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop();

      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const data = part.slice(6).replace(/\\n/g, "\n");
        if (data === "[DONE]") continue;

        assistantEl.textContent += data;
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    }
  } catch (err) {
    assistantEl.textContent = `Error: ${err.message}. Is the backend running on ${API_BASE}?`;
  } finally {
    inputEl.disabled = false;
    inputEl.focus();
  }
});