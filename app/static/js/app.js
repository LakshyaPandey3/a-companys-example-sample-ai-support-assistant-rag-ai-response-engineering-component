"use strict";

/* =========================================
   PurpleLotus AI Support Assistant
   Connects the frontend to the existing
   FastAPI RAG endpoints.
========================================= */

const API = {
    health: "/api/v1/health",
    chat: "/api/v1/chat"
};

const elements = {
    chatMessages: document.getElementById("chat-messages"),
    welcomeScreen: document.getElementById("welcome-screen"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendButton: document.getElementById("send-button"),
    newChatButton: document.getElementById("new-chat-button"),
    apiStatus: document.getElementById("api-status"),
    statusText: document.querySelector("#api-status .status-text")
};

let isRequestInProgress = false;


/* =========================================
   DOM helpers
========================================= */

function createElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) {
        element.className = className;
    }

    if (text !== undefined) {
        element.textContent = text;
    }

    return element;
}

function scrollToLatestMessage() {
    elements.chatMessages.scrollTop =
        elements.chatMessages.scrollHeight;
}

function setApiStatus(status, message) {
    elements.apiStatus.classList.remove("online", "offline");

    if (status === "online") {
        elements.apiStatus.classList.add("online");
    } else if (status === "offline") {
        elements.apiStatus.classList.add("offline");
    }

    elements.statusText.textContent = message;
}

function setLoading(isLoading) {
    isRequestInProgress = isLoading;

    elements.sendButton.disabled = isLoading;
    elements.questionInput.disabled = isLoading;
    elements.newChatButton.disabled = isLoading;

    elements.sendButton.querySelector("span").textContent =
        isLoading ? "Sending" : "Send";
}


/* =========================================
   Message rendering
========================================= */

function createMessageContainer(sender) {
    const isUser = sender === "user";

    const message = createElement(
        "article",
        isUser ? "message user" : "message assistant"
    );

    const avatar = createElement(
        "div",
        "message-avatar",
        isUser ? "You" : "✿"
    );

    avatar.setAttribute("aria-hidden", "true");

    const body = createElement("div", "message-body");

    const senderLabel = createElement(
        "div",
        "message-sender",
        isUser ? "You" : "PurpleLotus AI"
    );

    message.append(avatar, body);
    body.appendChild(senderLabel);

    return { message, body };
}

function addUserMessage(question) {
    const { message, body } = createMessageContainer("user");

    const bubble = createElement(
        "div",
        "message-bubble",
        question
    );

    body.appendChild(bubble);
    elements.chatMessages.appendChild(message);

    scrollToLatestMessage();
}

function addTypingIndicator() {
    const { message, body } = createMessageContainer("assistant");

    const indicator = createElement("div", "typing-indicator");
    indicator.setAttribute("role", "status");
    indicator.setAttribute("aria-label", "Generating a response");

    for (let index = 0; index < 3; index += 1) {
        indicator.appendChild(document.createElement("span"));
    }

    body.appendChild(indicator);
    elements.chatMessages.appendChild(message);

    scrollToLatestMessage();

    return message;
}

function addErrorMessage(messageText) {
    const { message, body } = createMessageContainer("assistant");

    const error = createElement(
        "div",
        "error-message",
        messageText
    );

    body.appendChild(error);
    elements.chatMessages.appendChild(message);

    scrollToLatestMessage();
}

function addSources(body, sources) {
    if (!Array.isArray(sources) || sources.length === 0) {
        return;
    }

    const section = createElement("section", "source-section");

    const heading = createElement(
        "div",
        "source-heading",
        "Sources used"
    );

    const list = createElement("div", "source-list");

    sources.forEach((source) => {
        if (
            !source ||
            typeof source.document_name !== "string" ||
            typeof source.page_number !== "number"
        ) {
            return;
        }

        const card = createElement("div", "source-card");

        const icon = createElement(
            "div",
            "source-file-icon",
            "PDF"
        );

        const details = createElement("div", "source-details");

        const name = createElement(
            "div",
            "source-name",
            source.document_name
        );

        const page = createElement(
            "div",
            "source-page",
            `Page ${source.page_number}`
        );

        details.append(name, page);
        card.append(icon, details);
        list.appendChild(card);
    });

    if (list.children.length === 0) {
        return;
    }

    section.append(heading, list);
    body.appendChild(section);
}

function addAnswerStatus(body, status, sources) {
    let label;

    if (status === "insufficient_evidence") {
        label = "Insufficient evidence in the knowledge base";
    } else if (sources.length > 0) {
        label = "Grounded in company documentation";
    } else {
        label = "Response generated";
    }

    const statusElement = createElement(
        "div",
        status === "insufficient_evidence"
            ? "answer-status insufficient"
            : "answer-status"
    );

    const dot = createElement("span", "answer-status-dot");
    dot.setAttribute("aria-hidden", "true");

    const text = createElement("span", "", label);

    statusElement.append(dot, text);
    body.appendChild(statusElement);
}

function addAssistantMessage(data) {
    const { message, body } = createMessageContainer("assistant");

    const answer = createElement(
        "div",
        "message-bubble",
        data.answer
    );

    body.appendChild(answer);

    const sources = Array.isArray(data.sources)
        ? data.sources
        : [];

    addSources(body, sources);
    addAnswerStatus(body, data.status, sources);

    elements.chatMessages.appendChild(message);

    scrollToLatestMessage();
}


/* =========================================
   API communication
========================================= */

async function checkApiHealth() {
    try {
        const response = await fetch(API.health, {
            method: "GET",
            headers: {
                "Accept": "application/json"
            }
        });

        if (!response.ok) {
            throw new Error("Health check failed");
        }

        const data = await response.json();

        if (data.status !== "healthy") {
            throw new Error("API is not healthy");
        }

        setApiStatus("online", "API connected");
        return true;

    } catch (error) {
        console.error("API health check failed:", error);

        setApiStatus("offline", "API unavailable");
        return false;
    }
}

async function sendQuestion(question) {
    if (isRequestInProgress) {
        return;
    }

    const cleanQuestion = question.trim();

    if (!cleanQuestion) {
        return;
    }

    if (cleanQuestion.length > 2000) {
        addErrorMessage(
            "Your question is too long. Please keep it within 2,000 characters."
        );
        return;
    }

    if (elements.welcomeScreen) {
        elements.welcomeScreen.hidden = true;
    }

    addUserMessage(cleanQuestion);

    elements.questionInput.value = "";
    elements.questionInput.style.height = "auto";

    setLoading(true);

    const typingMessage = addTypingIndicator();

    try {
        const response = await fetch(API.chat, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify({
                question: cleanQuestion
            })
        });

        if (!response.ok) {
            let errorMessage =
                "The support service could not process your question.";

            try {
                const errorData = await response.json();

                if (errorData.detail) {
                    console.error(
                        "Chat API returned an error:",
                        errorData.detail
                    );
                }
            } catch {
                // The response may not contain JSON.
            }

            throw new Error(errorMessage);
        }

        const data = await response.json();

        if (
            typeof data.answer !== "string" ||
            !data.answer.trim()
        ) {
            throw new Error(
                "The support service returned an invalid response."
            );
        }

        if (
            data.status !== "answered" &&
            data.status !== "insufficient_evidence"
        ) {
            throw new Error(
                "The support service returned an unexpected response status."
            );
        }

        typingMessage.remove();
        addAssistantMessage(data);

        setApiStatus("online", "API connected");

    } catch (error) {
        console.error("Question submission failed:", error);

        typingMessage.remove();

        addErrorMessage(
            error.message ||
            "Something went wrong. Please try again."
        );

        if (error instanceof TypeError) {
            setApiStatus("offline", "Connection problem");
        }

    } finally {
        setLoading(false);
        elements.questionInput.focus();
    }
}


/* =========================================
   Welcome screen and new conversation
========================================= */

function startNewChat() {
    if (isRequestInProgress) {
        return;
    }

    elements.chatMessages
        .querySelectorAll(".message")
        .forEach((message) => message.remove());

    if (elements.welcomeScreen) {
        elements.welcomeScreen.hidden = false;
    }

    elements.questionInput.value = "";
    elements.questionInput.style.height = "auto";

    elements.questionInput.focus();

    scrollToLatestMessage();
}


/* =========================================
   Event listeners
========================================= */

elements.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();

    sendQuestion(elements.questionInput.value);
});

elements.newChatButton.addEventListener("click", () => {
    startNewChat();
});

elements.chatMessages.addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-question]");

    if (!suggestion || isRequestInProgress) {
        return;
    }

    sendQuestion(suggestion.dataset.question);
});

elements.questionInput.addEventListener("keydown", (event) => {
    if (
        event.key === "Enter" &&
        !event.shiftKey &&
        !event.isComposing
    ) {
        event.preventDefault();
        elements.chatForm.requestSubmit();
    }
});

elements.questionInput.addEventListener("input", () => {
    elements.questionInput.style.height = "auto";

    elements.questionInput.style.height =
        `${Math.min(elements.questionInput.scrollHeight, 150)}px`;
});


/* =========================================
   Application startup
========================================= */

checkApiHealth();

console.info("PurpleLotus AI Support Assistant initialized.");
