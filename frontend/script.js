
/*
File: script.js
Project: DefectLens
Location: DefectLense/frontend/script.js
Purpose:
Connect the frontend dashboard with FastAPI.
Handle image preview, inspection, history, statistics,
reference gallery, inspection deletion and Top Matches
with reference image thumbnails.
Support JPG, JPEG, JFIF, PNG and WEBP images.
*/


// ============================================================
// Backend API Configuration
// ============================================================

const API_BASE_URL = "http://127.0.0.1:8000";


// ============================================================
// HTML Elements
// ============================================================

const inspectionForm = document.getElementById("inspectionForm");
const imageInput = document.getElementById("inspectionImage");
const imagePreview = document.getElementById("imagePreview");
const statusMessage = document.getElementById("statusMessage");
const inspectButton = document.getElementById("inspectButton");

const resultSection = document.getElementById("resultSection");
const verdictBadge = document.getElementById("verdictBadge");
const similarityScore = document.getElementById("similarityScore");
const thresholdValue = document.getElementById("thresholdValue");
const matchesContainer = document.getElementById("matchesContainer");

const historyTable = document.getElementById("historyTable");
const referenceGallery = document.getElementById("referenceGallery");


// ============================================================
// Utility: Display Status Messages
// ============================================================

function showMessage(message, isError = false) {
    if (!statusMessage) return;

    statusMessage.textContent = message;
    statusMessage.style.color = isError ? "#dc2626" : "#15803d";
}


// ============================================================
// Utility: Get Reference Image URL
// ============================================================

function getReferenceImageUrl(match) {
    if (match.image_url) {
        return new URL(match.image_url, API_BASE_URL).href;
    }

    if (match.reference_id) {
        return `${API_BASE_URL}/api/v1/reference/image/${encodeURIComponent(match.reference_id)}`;
    }

    return "";
}


// ============================================================
// Image Preview and Validation
// Supports JPG, JPEG, JFIF, PNG and WEBP
// ============================================================

imageInput.addEventListener("change", function () {
    const file = imageInput.files[0];

    if (!file) {
        imagePreview.removeAttribute("src");
        imagePreview.style.display = "none";
        return;
    }

    const allowedExtensions = [
        "jpg",
        "jpeg",
        "jfif",
        "png",
        "webp"
    ];

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedExtensions.includes(extension)) {
        showMessage(
            "Please select a JPG, JPEG, JFIF, PNG or WEBP image.",
            true
        );

        imageInput.value = "";
        imagePreview.style.display = "none";
        return;
    }

    if (file.size > 8 * 1024 * 1024) {
        showMessage("Image size must not exceed 8 MB.", true);

        imageInput.value = "";
        imagePreview.style.display = "none";
        return;
    }

    imagePreview.src = URL.createObjectURL(file);
    imagePreview.style.display = "block";

    showMessage("Image selected successfully.");
});


// ============================================================
// POST: Inspect Uploaded Image
// Endpoint: /api/v1/inspect
// ============================================================

inspectionForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    const file = imageInput.files[0];

    const componentName = document
        .getElementById("componentName")
        .value
        .trim();

    if (!file) {
        showMessage("Please select an image first.", true);
        return;
    }

    const formData = new FormData();

    if (componentName) {
        formData.append("component_name", componentName);
    }

    formData.append("file", file);

    inspectButton.disabled = true;
    inspectButton.textContent = "Inspecting...";

    showMessage("Please wait. AI inspection is running.");

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/inspect`,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Inspection failed."
            );
        }

        // Display inspection result and Top Matches
        displayInspectionResult(data);

        showMessage("Inspection completed successfully.");

        // Refresh dashboard information
        await Promise.all([
            loadStatistics(),
            loadInspectionHistory()
        ]);

    } catch (error) {
        console.error("Inspection error:", error);
        showMessage(error.message, true);

    } finally {
        inspectButton.disabled = false;
        inspectButton.textContent = "Inspect Image";
    }
});


// ============================================================
// Display Inspection Result
// Includes Top Matching Reference Image Thumbnails
// ============================================================

function displayInspectionResult(data) {

    const verdict = data.verdict || "UNKNOWN";

    const score = Number(data.similarity_score);
    const threshold = Number(data.similarity_threshold);

    resultSection.style.display = "block";

    // Display verdict
    verdictBadge.textContent = verdict;

    verdictBadge.className =
        `verdict-badge ${verdict.toLowerCase()}`;

    // Display similarity score
    similarityScore.textContent =
        Number.isFinite(score)
            ? score.toFixed(4)
            : "N/A";

    // Display threshold
    thresholdValue.textContent =
        Number.isFinite(threshold)
            ? threshold.toFixed(4)
            : "N/A";

    // Get matching references
    const matches = data.top_matches || [];

    matchesContainer.innerHTML = "";

    if (matches.length === 0) {
        matchesContainer.textContent =
            "No matching references found.";

        return;
    }

    // Display each matching reference
    matches.forEach((match, index) => {

        const card = document.createElement("div");
        card.className = "match-card";

        // Reference thumbnail
        const image = document.createElement("img");

        image.className = "match-image";
        image.alt = "Matching reference image";

        image.src = getReferenceImageUrl(match);

        image.onerror = function () {
            this.alt = "Reference image unavailable";
            this.style.display = "none";
        };

        // Reference details container
        const details = document.createElement("div");
        details.className = "match-details";

        // Match heading
        const heading = document.createElement("h4");

        heading.textContent =
            `Match ${index + 1}: ${match.component_name || "Unknown Component"}`;

        // Category
        const category = document.createElement("p");

        category.textContent =
            `Category: ${match.category || "Unknown"}`;

        // Similarity
        const similarity = document.createElement("p");

        const matchScore = Number(match.similarity);

        similarity.textContent =
            `Similarity: ${
                Number.isFinite(matchScore)
                    ? matchScore.toFixed(4)
                    : "N/A"
            }`;

        // Filename
        const filename = document.createElement("p");

        filename.textContent =
            `Filename: ${match.filename || "N/A"}`;

        // Add all details
        details.append(
            heading,
            category,
            similarity,
            filename
        );

        // Add image and details to card
        card.append(
            image,
            details
        );

        matchesContainer.appendChild(card);
    });
}


// ============================================================
// GET: Load Inspection Statistics
// Endpoint: /api/v1/inspections/stats
// ============================================================

async function loadStatistics() {

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/inspections/stats`
        );

        if (!response.ok) {
            throw new Error("Could not load statistics.");
        }

        const data = await response.json();

        document.getElementById("totalInspections").textContent =
            data.total_inspections ?? 0;

        document.getElementById("passCount").textContent =
            data.pass_count ?? 0;

        document.getElementById("defectCount").textContent =
            data.defect_count ?? 0;

    } catch (error) {
        console.error("Statistics error:", error);
    }
}


// ============================================================
// GET: Load Inspection History
// Endpoint: /api/v1/inspections
// ============================================================

async function loadInspectionHistory() {

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/inspections?page=1&limit=50`
        );

        if (!response.ok) {
            throw new Error("Could not load inspection history.");
        }

        const data = await response.json();

        historyTable.innerHTML = "";

        const inspections = data.inspections || [];

        inspections.forEach(item => {

            const row = document.createElement("tr");

            // Component name
            const componentCell = document.createElement("td");

            componentCell.textContent =
                item.component_name || "N/A";

            // Verdict
            const verdictCell = document.createElement("td");

            verdictCell.textContent =
                item.verdict || "N/A";

            // Similarity
            const similarityCell = document.createElement("td");

            const score = Number(item.similarity_score);

            similarityCell.textContent =
                Number.isFinite(score)
                    ? score.toFixed(4)
                    : "N/A";

            // Date
            const dateCell = document.createElement("td");

            dateCell.textContent = item.created_at
                ? new Date(item.created_at).toLocaleString()
                : "N/A";

            // Action
            const actionCell = document.createElement("td");

            const deleteButton = document.createElement("button");

            deleteButton.textContent = "Delete";
            deleteButton.type = "button";
            deleteButton.style.background = "#dc2626";

            deleteButton.addEventListener("click", function () {
                deleteInspection(item._id);
            });

            actionCell.appendChild(deleteButton);

            row.append(
                componentCell,
                verdictCell,
                similarityCell,
                dateCell,
                actionCell
            );

            historyTable.appendChild(row);
        });

        if (inspections.length === 0) {
            historyTable.innerHTML =
                '<tr><td colspan="5">No inspection records found.</td></tr>';
        }

    } catch (error) {
        console.error("History error:", error);

        historyTable.innerHTML =
            '<tr><td colspan="5">Could not load inspection history.</td></tr>';
    }
}


// ============================================================
// DELETE: Inspection
// Endpoint: /api/v1/inspections/{inspection_id}
// ============================================================

async function deleteInspection(inspectionId) {

    const confirmed = window.confirm(
        "Are you sure you want to delete this inspection?"
    );

    if (!confirmed) return;

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/inspections/${encodeURIComponent(inspectionId)}`,
            {
                method: "DELETE"
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Could not delete inspection."
            );
        }

        showMessage("Inspection deleted successfully.");

        await Promise.all([
            loadInspectionHistory(),
            loadStatistics()
        ]);

    } catch (error) {
        console.error("Delete error:", error);
        showMessage(error.message, true);
    }
}


// ============================================================
// GET: Load Reference Gallery
// Endpoint: /api/v1/reference
// ============================================================

async function loadReferenceGallery() {

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/reference`
        );

        if (!response.ok) {
            throw new Error("Could not load reference gallery.");
        }

        const data = await response.json();

        referenceGallery.innerHTML = "";

        const references = data.references || [];

        references.forEach(reference => {

            const card = document.createElement("div");

            card.className = "gallery-card";

            // Reference image
            const image = document.createElement("img");

            image.src = new URL(
                reference.image_url,
                API_BASE_URL
            ).href;

            image.alt =
                reference.component_name || "Reference image";

            image.style.width = "100%";
            image.style.height = "180px";
            image.style.objectFit = "cover";
            image.style.borderRadius = "8px";

            image.onerror = function () {
                this.alt = "Image unavailable";
            };

            // Component name
            const title = document.createElement("h4");

            title.textContent =
                reference.component_name || "Component";

            // Category
            const category = document.createElement("p");

            category.textContent =
                `Category: ${reference.category || "N/A"}`;

            // Description
            const description = document.createElement("p");

            description.textContent =
                reference.description || "";

            card.append(
                image,
                title,
                category,
                description
            );

            referenceGallery.appendChild(card);
        });

        if (references.length === 0) {
            referenceGallery.textContent =
                "No reference images available.";
        }

    } catch (error) {
        console.error("Gallery error:", error);

        referenceGallery.textContent =
            "Could not load reference gallery.";
    }
}


// ============================================================
// Refresh History Button
// ============================================================

document.getElementById("refreshHistory").addEventListener(
    "click",
    loadInspectionHistory
);


// ============================================================
// Initialize Dashboard
// ============================================================

async function initializeDashboard() {

    await Promise.all([
        loadStatistics(),
        loadInspectionHistory(),
        loadReferenceGallery()
    ]);
}

initializeDashboard();
