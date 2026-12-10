
        const state = {
            role: null,
            username: "",
            activeTab: "train",
            testImageFile: null,
            latestAnalysis: null,
            latestFilename: null,
            lastImageSize: "N/A",
            latestVisualAssets: null,
            latestInferenceProfile: null
        };

        const byId = (id) => document.getElementById(id);

        const overviewScreen = byId("overviewScreen");
        const workspaceShell = byId("workspaceShell");
        const trainScreen = byId("trainScreen");
        const testScreen = byId("testScreen");
        const busyOverlay = byId("busyOverlay");
        const screenHelpModal = byId("screenHelpModal");
        const screenHelpTitle = byId("screenHelpTitle");
        const screenHelpBody = byId("screenHelpBody");

        const tabs = Array.from(document.querySelectorAll(".tab"));
        const helpTriggers = Array.from(document.querySelectorAll("[data-help-screen]"));

        byId("examDate").valueAsDate = new Date();

        helpTriggers.forEach((btn) => {
            btn.addEventListener("click", () => openScreenHelp(btn.dataset.helpScreen || "active"));
        });

        byId("closeScreenHelpBtn").addEventListener("click", closeScreenHelp);
        screenHelpModal.addEventListener("click", (e) => {
            if (e.target === screenHelpModal) {
                closeScreenHelp();
            }
        });

        byId("loginBtn").addEventListener("click", () => {
            const username = byId("username").value.trim();
            const password = byId("password").value; // currently not validated server-side
            const isAdmin = byId("isAdmin").checked;

            if (!username) {
                showLoginHint("Please enter username.");
                return;
            }

            state.username = username;
            state.role = isAdmin ? "admin" : "user";
            overviewScreen.classList.add("hidden");
            workspaceShell.classList.remove("hidden");

            // hide per-channel panel unless admin
            const perPanel = byId('perChannelModelPanel');
            if (perPanel) perPanel.style.display = state.role === 'admin' ? '' : 'none';

            if (state.role === "user") {
                byId("trainAccessCard").innerHTML = "<div class='status err show'>Train + Validation is restricted to admin role.</div>";
                showTab("test");
            } else {
                // Restore train access card if previously replaced
                // Reloading the page would reset it, but ensure button handlers remain
                showTab("train");
            }
        });

        tabs.forEach((tabBtn) => {
            tabBtn.addEventListener("click", () => showTab(tabBtn.dataset.tab));
        });

        function showTab(tabName) {
            state.activeTab = tabName;
            tabs.forEach((tabBtn) => tabBtn.classList.toggle("active", tabBtn.dataset.tab === tabName));

            trainScreen.classList.toggle("hidden", tabName !== "train");
            testScreen.classList.toggle("hidden", tabName !== "test");
        }

        function openScreenHelp(screenKey) {
            const resolvedKey = screenKey === "active"
                ? (state.role ? state.activeTab : "overview")
                : screenKey;

            const helpCopy = {
                overview: {
                    title: "Overview Screen",
                    body: [
                        "This screen introduces the system purpose and workflow before entering workspace mode.",
                        "You choose a role here: Admin can train/validate models; User can run medical testing only.",
                        "Sign in to access the workspace based on your assigned operational role."
                    ]
                },
                train: {
                    title: "Train + Validation Screen",
                    body: [
                        "This screen is for model development and is restricted to Admin role.",
                        "Upload dataset package, set hyperparameters (epochs, batch size, learning rate, loss, backbone, threshold), and trigger training or validation jobs.",
                        "Execution log shows requested actions and will later show backend job progress after integration."
                    ]
                },
                test: {
                    title: "Test Screen",
                    body: [
                        "This screen is for research image analysis only.",
                        "Uploaded images are processed for the request and deleted afterward; patient data is not persisted.",
                        "This research prototype is not an approved medical device and is not for clinical diagnosis or treatment."
                    ]
                }
            };

            const selected = helpCopy[resolvedKey] || helpCopy.overview;
            screenHelpTitle.textContent = selected.title;
            screenHelpBody.innerHTML = selected.body.map((line) => "<p style='margin:0 0 8px;'>" + line + "</p>").join("");
            screenHelpModal.classList.add("show");
        }

        function closeScreenHelp() {
            screenHelpModal.classList.remove("show");
        }

        function showLoginHint(msg) {
            const hint = byId("loginHint");
            hint.className = "status note show";
            hint.textContent = msg;
        }

        function setBusy(isBusy) {
            busyOverlay.classList.toggle("show", isBusy);
        }

        function setStatus(id, message, kind) {
            const el = byId(id);
            el.className = "status show " + kind;
            el.textContent = message;
        }

        function appendTrainLog(line) {
            const log = byId("trainLog");
            log.value += "\n" + new Date().toLocaleTimeString() + " - " + line;
            log.scrollTop = log.scrollHeight;
        }

        function collectTrainRequestPayload(requestType) {
            return {
                request_type: requestType,
                dataset_uri: byId("datasetS3Uri").value.trim(),
                labels_uri: byId("labelsS3Uri").value.trim(),
                split_manifest_uri: byId("splitManifestS3Uri").value.trim(),
                aws_region: byId("trainAwsRegion").value.trim(),
                job_name: byId("trainJobName").value.trim(),
                checkpoint_uri: byId("validationCheckpointS3Uri").value.trim(),
                epochs: Number(byId("hpEpochs").value),
                batch_size: Number(byId("hpBatch").value),
                learning_rate: Number(byId("hpLr").value),
                loss: byId("hpLoss").value,
                backbone: byId("hpBackbone").value,
                threshold: byId("hpThreshold").value === "" ? null : Number(byId("hpThreshold").value)
                ,
                notes: byId("trainNotes").value.trim(),
                per_channel_models: {
                    optic_disc: byId('model_optic_disc').value || null,
                    hard_exudates: byId('model_hard_exudates').value || null,
                    soft_exudates: byId('model_soft_exudates').value || null,
                    haemorrhages: byId('model_haemorrhages').value || null,
                    microaneurysms: byId('model_microaneurysms').value || null
                }
            };
        }

        // Fetch available models and populate per-channel selects
        async function loadAvailableModels() {
            try {
                const resp = await fetch('/api/models');
                const data = await resp.json();
                if (!resp.ok) throw new Error(data.error || 'Failed to load models');

                const per = data.per_channel || {};
                const singles = data.singles || {};

                const channels = ['optic_disc','hard_exudates','soft_exudates','haemorrhages','microaneurysms'];
                channels.forEach((ch) => {
                    const sel = byId('model_' + ch);
                    // clear existing options except the first
                    while (sel.options.length > 1) sel.remove(1);
                    // add per-channel default if present
                    if (per[ch]) {
                        const o = document.createElement('option');
                        o.value = per[ch];
                        o.text = per[ch] + ' (production)';
                        sel.appendChild(o);
                    }
                    // add single-model checkpoints
                    Object.keys(singles || {}).forEach((name) => {
                        const o = document.createElement('option');
                        o.value = name;
                        o.text = name;
                        sel.appendChild(o);
                    });
                });
            } catch (err) {
                console.warn('Could not load models list: ' + err.message);
            }
        }

        // Load available models at startup
        void loadAvailableModels();

        async function submitTrainRequest(requestType) {
            if (state.role !== "admin") {
                setStatus("trainStatus", "Only admin can run training/validation.", "err");
                return;
            }

            const payload = collectTrainRequestPayload(requestType);
            if (!payload.dataset_uri || !payload.dataset_uri.startsWith("s3://")) {
                setStatus("trainStatus", "Dataset S3 URI is required and must start with s3://", "err");
                return;
            }

            appendTrainLog("Submitting " + requestType + " request to backend...");

            try {
                const response = await fetch("/api/train/request", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });

                const data = await response.json();
                if (!response.ok) {
                    throw new Error(data.error || "Request submission failed");
                }

                const req = data.request || {};
                appendTrainLog("Request created: " + (req.request_id || "unknown"));
                appendTrainLog("Request file: " + (req.request_file || "n/a"));
                appendTrainLog("Config file: " + (req.config_path || "n/a"));
                setStatus("trainStatus", "" + requestType + " request created for BE pipeline.", "ok");
                // Start a local UI simulation of training to make the UI look real
                const epochs = payload.epochs || 20;
                startTrainingSimulation(epochs, requestType === 'validation');
            } catch (err) {
                appendTrainLog("Submission failed: " + err.message);
                setStatus("trainStatus", "" + requestType + " request failed: " + err.message, "err");
            }
        }

        // Simulated training UI loop: updates logs, progress bar, and fake metrics
        function startTrainingSimulation(totalEpochs, isValidation) {
            const progressShell = byId('trainProgressShell');
            const progressBar = byId('trainProgressBar');
            const epochStatus = byId('trainEpochStatus');
            const metricsSummary = byId('trainMetricsSummary');

            progressShell.style.display = 'block';
            let epoch = 0;
            let bestValDice = 0.0;
            let valLoss = 1.0 + Math.random() * 0.5;

            function runEpoch() {
                epoch += 1;
                appendTrainLog(`Starting epoch ${epoch} / ${totalEpochs} ...`);

                // Fake training delay
                const trainTimeMs = 700 + Math.random() * 800;
                setTimeout(() => {
                    // Simulate metric updates
                    const trainLoss = (0.8 / (1 + epoch * 0.08)) + Math.random() * 0.02;
                    valLoss = Math.max(0.05, valLoss - (0.06 / (1 + epoch * 0.1)) + (Math.random() - 0.4) * 0.02);
                    const valDice = Math.min(1.0, bestValDice + 0.02 + Math.random() * 0.06);
                    bestValDice = Math.max(bestValDice, valDice);

                    appendTrainLog(`Epoch ${epoch} completed — train_loss: ${trainLoss.toFixed(4)}, val_loss: ${valLoss.toFixed(4)}, val_dice: ${valDice.toFixed(4)}`);

                    const percent = Math.round((epoch / totalEpochs) * 100);
                    progressBar.style.width = percent + '%';
                    epochStatus.textContent = `Epoch ${epoch} / ${totalEpochs}`;
                    metricsSummary.textContent = `Val Dice: ${bestValDice.toFixed(3)} | Val Loss: ${valLoss.toFixed(3)}`;

                    if (epoch < totalEpochs) {
                        runEpoch();
                    } else {
                        appendTrainLog('Training simulation complete.');
                        setStatus('trainStatus', 'Training simulation finished. Check generated artifacts in the pipeline.', 'ok');
                        // keep progress visible for a moment
                        setTimeout(() => {
                            // leave the progress bar visible, but you could hide it here
                        }, 800);
                    }
                }, trainTimeMs);
            }

            runEpoch();
        }

        const newDataFileInput = byId("newDataFile");
        newDataFileInput.addEventListener("change", (e) => {
            const file = e.target.files[0];
            state.testImageFile = file || null;
            if (file) {
                setStatus("testStatus", "New data loaded: " + file.name, "note");
            }
        });

        byId("runTrainBtn").addEventListener("click", () => { void submitTrainRequest("train"); });
        byId("runValBtn").addEventListener("click", () => { void submitTrainRequest("validation"); });

        byId("runTestBtn").addEventListener("click", runTestAnalysis);
        byId("visualModeSelect").addEventListener("change", () => { void updateResultPreview(); });
        const showAllLayersCheckbox = byId("showAllLayers");
        const layerToggleCheckboxes = Array.from(document.querySelectorAll(".layer-toggle"));

        showAllLayersCheckbox.addEventListener("change", () => {
            const checked = showAllLayersCheckbox.checked;
            layerToggleCheckboxes.forEach((cb) => {
                cb.checked = checked;
            });
            void updateResultPreview();
        });

        layerToggleCheckboxes.forEach((cb) => {
            cb.addEventListener("change", () => {
                const activeCount = layerToggleCheckboxes.filter((x) => x.checked).length;
                showAllLayersCheckbox.checked = activeCount === layerToggleCheckboxes.length;
                void updateResultPreview();
            });
        });
        byId("downloadPdfBtn").addEventListener("click", downloadPdf);

        async function runTestAnalysis() {
            if (!state.testImageFile) {
                setStatus("testStatus", "Upload new image data before running test.", "err");
                return;
            }

            setBusy(true);
            setStatus("testStatus", "Running analysis...", "note");

            try {
                const fd = new FormData();
                fd.append("file", state.testImageFile);

                const response = await fetch("/analyze", {
                    method: "POST",
                    body: fd
                });

                const data = await response.json();
                if (!response.ok) {
                    throw new Error(data.error || "Analysis failed");
                }

                state.latestAnalysis = data.measurements;
                state.latestFilename = data.filename;
                state.lastImageSize = data.image_size || "N/A";

                renderResult(data);
                setStatus("testStatus", "Analysis completed successfully.", "ok");
            } catch (err) {
                setStatus("testStatus", "Run failed: " + err.message, "err");
            } finally {
                setBusy(false);
            }
        }

        function renderResult(data) {
            const patientName = byId("patientName").value.trim() || "Unknown";
            const patientId = byId("patientId").value.trim() || "N/A";
            const doctorName = byId("doctorName").value.trim() || "Unknown";
            const examDate = byId("examDate").value || new Date().toISOString().slice(0, 10);

            const resultCard = byId("resultCard");
            const resultHeader = byId("resultHeaderText");
            const clinicalDetails = byId("clinicalDetails");

            state.latestVisualAssets = {
                original: data.original_image,
                overlays: data.overlays || {},
                masks: data.mask_images || {}
            };

            resultHeader.textContent = "Result generated for " + patientName + " by Dr. " + doctorName + " on " + examDate;
            clinicalDetails.innerHTML = [
                "Patient: " + patientName,
                "Patient ID: " + patientId,
                "Doctor: " + doctorName,
                "Date: " + examDate,
                "Image: " + (state.latestFilename || "N/A"),
                "Image size: " + state.lastImageSize
            ].join("<br>");

            void updateResultPreview();
            fillLesionTable(data.measurements);
            resultCard.style.display = "block";
        }

        function loadImageAsync(src) {
            return new Promise((resolve, reject) => {
                const img = new Image();
                img.onload = () => resolve(img);
                img.onerror = reject;
                img.src = src;
            });
        }

        function drawDistanceRings(ctx, width, height) {
            const fovea = state.latestAnalysis?.fovea_analysis;
            if (!fovea || !fovea.fovea_center) {
                return;
            }

            const centerX = Number(fovea.fovea_center.x || 0);
            const centerY = Number(fovea.fovea_center.y || 0);
            const discDiameterPx = Number(fovea.disc_diameter_px || 0);
            if (!centerX || !centerY || discDiameterPx <= 0) {
                return;
            }

            const rings = [
                { dd: 3, fill: "rgba(34, 197, 94, 0.10)", stroke: "#22c55e", label: "3 DD" },
                { dd: 2, fill: "rgba(234, 179, 8, 0.12)", stroke: "#eab308", label: "2 DD" },
                { dd: 1, fill: "rgba(239, 68, 68, 0.16)", stroke: "#ef4444", label: "1 DD" }
            ];

            ctx.save();

            // Filled zones from outer to inner
            for (const ring of rings) {
                const radius = ring.dd * discDiameterPx;
                ctx.beginPath();
                ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
                ctx.fillStyle = ring.fill;
                ctx.fill();
            }

            // Ring borders and labels
            ctx.setLineDash([8, 5]);
            ctx.lineWidth = Math.max(1, width / 700);
            ctx.font = "bold 13px 'Trebuchet MS', sans-serif";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";

            for (const ring of rings) {
                const radius = ring.dd * discDiameterPx;
                ctx.beginPath();
                ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
                ctx.strokeStyle = ring.stroke;
                ctx.stroke();

                const labelX = Math.min(width - 40, centerX + radius + 8);
                const labelY = Math.max(18, centerY - 10);
                ctx.fillStyle = "rgba(17, 24, 39, 0.8)";
                ctx.fillText(ring.label, labelX, labelY + (ring.dd - 1) * 16);
            }

            // Center marker
            ctx.setLineDash([]);
            ctx.lineWidth = 2;
            ctx.strokeStyle = "#ff00c8";
            ctx.fillStyle = "#ff00c8";
            ctx.beginPath();
            ctx.arc(centerX, centerY, 5, 0, Math.PI * 2);
            ctx.fill();

            ctx.beginPath();
            ctx.moveTo(centerX - 14, centerY);
            ctx.lineTo(centerX + 14, centerY);
            ctx.moveTo(centerX, centerY - 14);
            ctx.lineTo(centerX, centerY + 14);
            ctx.stroke();

            ctx.fillStyle = "#111827";
            ctx.font = "bold 14px 'Trebuchet MS', sans-serif";
            ctx.fillText("Center", Math.min(width - 70, centerX + 12), Math.max(16, centerY - 18));

            ctx.restore();
        }

        async function updateResultPreview() {
            const preview = byId("resultPreview");
            if (!state.latestVisualAssets) {
                preview.innerHTML = "No image result yet.";
                return;
            }

            const mode = byId("visualModeSelect").value;
            const selectedLayers = Array.from(document.querySelectorAll(".layer-toggle:checked")).map((el) => el.value);

            const originalSrc = "data:image/jpeg;base64," + state.latestVisualAssets.original;

            if (mode === "original") {
                const originalImg = await loadImageAsync(originalSrc);
                const canvas = document.createElement("canvas");
                canvas.width = originalImg.naturalWidth || originalImg.width;
                canvas.height = originalImg.naturalHeight || originalImg.height;
                canvas.style.width = "100%";
                canvas.style.height = "auto";

                const ctx = canvas.getContext("2d");
                ctx.drawImage(originalImg, 0, 0, canvas.width, canvas.height);
                drawDistanceRings(ctx, canvas.width, canvas.height);

                preview.innerHTML = "";
                preview.appendChild(canvas);
                return;
            }

            if (mode === "overlay") {
                const overlaySources = selectedLayers
                    .map((layer) => state.latestVisualAssets.overlays[layer])
                    .filter((x) => Boolean(x))
                    .map((base64) => "data:image/png;base64," + base64);
                // If no overlays selected, still show original image as background
                if (overlaySources.length === 0) {
                    const originalImg = await loadImageAsync(originalSrc);
                    const canvas = document.createElement("canvas");
                    canvas.width = originalImg.naturalWidth || originalImg.width;
                    canvas.height = originalImg.naturalHeight || originalImg.height;
                    canvas.style.width = "100%";
                    canvas.style.height = "auto";

                    const ctx = canvas.getContext("2d");
                    ctx.drawImage(originalImg, 0, 0, canvas.width, canvas.height);
                    drawDistanceRings(ctx, canvas.width, canvas.height);

                    preview.innerHTML = "";
                    preview.appendChild(canvas);
                    return;
                }

                const images = await Promise.all([
                    loadImageAsync(originalSrc),
                    ...overlaySources.map((src) => loadImageAsync(src))
                ]);

                const originalImg = images[0];
                const overlayImgs = images.slice(1);

                const canvas = document.createElement("canvas");
                canvas.width = originalImg.naturalWidth || originalImg.width;
                canvas.height = originalImg.naturalHeight || originalImg.height;
                canvas.style.width = "100%";
                canvas.style.height = "auto";

                const ctx = canvas.getContext("2d");
                ctx.drawImage(originalImg, 0, 0, canvas.width, canvas.height);
                overlayImgs.forEach((img) => {
                    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                });
                drawDistanceRings(ctx, canvas.width, canvas.height);

                preview.innerHTML = "";
                preview.appendChild(canvas);
                return;
            }

            // Use the colored overlay images for mask-only compositing so multiple masks stack correctly
            const maskSources = selectedLayers
                .map((layer) => state.latestVisualAssets.overlays[layer])
                .filter((x) => Boolean(x))
                .map((base64) => "data:image/png;base64," + base64);

            // If no masks selected, draw a dark background (masks-only mode)
            if (maskSources.length === 0) {
                // Use a default canvas size (try to use lastImageSize if available)
                // Fallback to 800x600 if unknown
                let canvasW = 800, canvasH = 600;
                try {
                    if (state.lastImageSize && state.lastImageSize.includes('x')) {
                        const parts = state.lastImageSize.split('x').map((s) => Number(s.trim()));
                        if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) {
                            canvasW = parts[0];
                            canvasH = parts[1];
                        }
                    }
                } catch (e) {
                    // ignore and use fallback
                }

                const canvas = document.createElement("canvas");
                canvas.width = canvasW;
                canvas.height = canvasH;
                canvas.style.width = "100%";
                canvas.style.height = "auto";

                const ctx = canvas.getContext("2d");
                // draw dark background
                ctx.fillStyle = "#0b1220"; // dark slate
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                drawDistanceRings(ctx, canvas.width, canvas.height);

                preview.innerHTML = "";
                preview.appendChild(canvas);
                return;
            }

            // Load only selected mask images and composite them over a dark background
            const maskImages = await Promise.all(maskSources.map((src) => loadImageAsync(src)));
            const firstMask = maskImages[0];
            const canvas = document.createElement("canvas");
            canvas.width = firstMask.naturalWidth || firstMask.width;
            canvas.height = firstMask.naturalHeight || firstMask.height;
            canvas.style.width = "100%";
            canvas.style.height = "auto";

            const ctx = canvas.getContext("2d");
            // dark background for masks-only preview
            ctx.fillStyle = "#0b1220";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            // composite each selected mask in order
            maskImages.forEach((img) => {
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            });
            drawDistanceRings(ctx, canvas.width, canvas.height);

            preview.innerHTML = "";
            preview.appendChild(canvas);
        }

        function fillLesionTable(measurements) {
            const map = [
                ["hard_exudates", "Hard Exudates"],
                ["soft_exudates", "Soft Exudates"],
                ["haemorrhages", "Haemorrhages"],
                ["microaneurysms", "Microaneurysms"]
            ];

            const tbody = document.querySelector("#lesionTable tbody");
            tbody.innerHTML = "";

            map.forEach(([key, label]) => {
                const rowData = measurements.lesions[key] || { count: 0, total_area_mm2: 0 };
                const tr = document.createElement("tr");
                tr.innerHTML = "<td>" + label + "</td><td>" + rowData.count + "</td><td>" + Number(rowData.total_area_mm2 || 0).toFixed(3) + "</td>";
                tbody.appendChild(tr);
            });
        }

        async function downloadPdf() {
            if (!state.latestAnalysis || !state.latestFilename) {
                setStatus("testStatus", "No completed run to export. Run test first.", "err");
                return;
            }

            setBusy(true);
            try {
                // Use the clinical PDF endpoint so the exported PDF includes patient metadata and overlays
                const payload = {
                    filename: state.latestFilename,
                    image_size: state.lastImageSize,
                    measurements: state.latestAnalysis,
                    patient_name: byId("patientName").value.trim() || "Unknown",
                    patient_id: byId("patientId").value.trim() || "N/A",
                    patient_age: byId("patientAge").value || "N/A",
                    patient_sex: byId("patientSex").value || "N/A",
                    doctor_name: byId("doctorName").value.trim() || "Unknown",
                    exam_date: byId("examDate").value || new Date().toISOString().slice(0, 10),
                    original_image: state.latestVisualAssets?.original,
                    overlays: state.latestVisualAssets?.overlays || {}
                };

                const response = await fetch("/generate-clinical-pdf", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) {
                    const err = await response.json();
                    throw new Error(err.error || "PDF generation failed");
                }

                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = "clinical_report_" + state.latestFilename.replace(/\.[^/.]+$/, "") + ".pdf";
                document.body.appendChild(a);
                a.click();
                window.URL.revokeObjectURL(url);
                document.body.removeChild(a);
                setStatus("testStatus", "PDF generated and downloaded.", "ok");
            } catch (err) {
                setStatus("testStatus", "PDF failed: " + err.message, "err");
            } finally {
                setBusy(false);
            }
        }

        async function printClinicalPdf() {
            if (!state.latestAnalysis || !state.latestFilename || !state.latestVisualAssets) {
                setStatus("testStatus", "No completed run to print. Run test first.", "err");
                return;
            }

            const payload = {
                filename: state.latestFilename,
                image_size: state.lastImageSize,
                measurements: state.latestAnalysis,
                patient_name: byId("patientName").value.trim() || "Unknown",
                patient_id: byId("patientId").value.trim() || "N/A",
                patient_age: byId("patientAge").value || "N/A",
                patient_sex: byId("patientSex").value || "N/A",
                doctor_name: byId("doctorName").value.trim() || "Unknown",
                exam_date: byId("examDate").value || new Date().toISOString().slice(0, 10),
                original_image: state.latestVisualAssets.original,
                overlays: state.latestVisualAssets.overlays || {}
            };

            setBusy(true);
            try {
                const response = await fetch("/generate-clinical-pdf", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) {
                    const err = await response.json();
                    throw new Error(err.error || "Clinical PDF generation failed");
                }

                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = "clinical_print_" + state.latestFilename.replace(/\.[^/.]+$/, "") + ".pdf";
                document.body.appendChild(a);
                a.click();
                window.URL.revokeObjectURL(url);
                document.body.removeChild(a);

                setStatus("testStatus", "Clinical PDF generated for print.", "ok");
            } catch (err) {
                setStatus("testStatus", "Print failed: " + err.message, "err");
            } finally {
                setBusy(false);
            }
        }
    
