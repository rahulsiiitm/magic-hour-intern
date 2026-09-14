// Magic Hour Subtitle Studio — y2wait Architecture Frontend Controller

(function () {
  'use strict';

  // State
  let selectedVideo = null;
  let currentJobId = null;
  let pollInterval = null;
  let isGenerating = false;
  let activeView = 'subtitled';

  // DOM Elements
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const sampleGrid = document.getElementById('sample-grid');
  const videoMeta = document.getElementById('video-meta');
  const metaFilename = document.getElementById('meta-filename');
  const metaDuration = document.getElementById('meta-duration');
  const metaRes = document.getElementById('meta-res');
  const metaSize = document.getElementById('meta-size');

  const presetSelect = document.getElementById('preset-select');
  const generateBtn = document.getElementById('generate-btn');
  const btnSpinner = document.getElementById('btn-spinner');

  const progressCard = document.getElementById('progress-card');
  const progressFill = document.getElementById('progress-fill');
  const progressPct = document.getElementById('progress-pct');
  const stageName = document.getElementById('stage-name');
  const terminalLogs = document.getElementById('terminal-logs');

  const playersStage = document.getElementById('players-stage');
  const outputView = document.getElementById('output-view');
  const inputView = document.getElementById('input-view');
  const outputVideo = document.getElementById('output-video');
  const inputVideo = document.getElementById('input-video');
  const outputEmpty = document.getElementById('output-empty');
  const syncPlayBtn = document.getElementById('sync-play-btn');
  const downloadBtn = document.getElementById('download-btn');
  const deckTabs = document.querySelectorAll('.view-tab');

  const inspectorModule = document.getElementById('inspector-module');
  const inspMood = document.getElementById('insp-mood');
  const inspPalette = document.getElementById('insp-palette');
  const funnelApplied = document.getElementById('funnel-applied');
  const funnelFallback = document.getElementById('funnel-fallback');
  const captionCount = document.getElementById('caption-count');
  const captionTimeline = document.getElementById('caption-timeline');

  const ollamaBox = document.getElementById('ollama-box');
  const ollamaDot = document.getElementById('ollama-dot');
  const ollamaLabel = document.getElementById('ollama-label');
  const ollamaStatusText = document.getElementById('ollama-status-text');

  // Initialize
  init();

  async function init() {
    setupEventListeners();
    await loadPresetsAndStatus();
    await loadSamples();
  }

  function setupEventListeners() {
    // Dropzone
    dropzone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelected);

    ['dragenter', 'dragover'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-over');
      });
    });
    ['dragleave', 'drop'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
      });
    });
    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files.length) {
        uploadFile(e.dataTransfer.files[0]);
      }
    });

    // Generate click
    generateBtn.addEventListener('click', startGeneration);

    // Deck View Tabs
    deckTabs.forEach(tab => {
      tab.addEventListener('click', () => switchView(tab.dataset.view));
    });

    // Video Synchronization
    outputVideo.addEventListener('seeked', () => {
      if (activeView === 'compare' && Math.abs(outputVideo.currentTime - inputVideo.currentTime) > 0.15) {
        inputVideo.currentTime = outputVideo.currentTime;
      }
    });
    inputVideo.addEventListener('seeked', () => {
      if (activeView === 'compare' && Math.abs(inputVideo.currentTime - outputVideo.currentTime) > 0.15) {
        outputVideo.currentTime = inputVideo.currentTime;
      }
    });

    syncPlayBtn.addEventListener('click', toggleSyncPlay);
  }

  async function loadPresetsAndStatus() {
    try {
      const res = await fetch('/api/presets');
      const data = await res.json();

      // Populate presets
      if (data.presets && data.presets.length) {
        presetSelect.innerHTML = '';
        data.presets.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.id;
          opt.textContent = `${p.label} — ${p.description}`;
          presetSelect.appendChild(opt);
        });
      }

      // Check Ollama
      if (data.ollama && data.ollama.available) {
        ollamaLabel.textContent = 'Ollama Active';
        ollamaDot.className = 'meta-box-dot';
        ollamaStatusText.textContent = 'LOCAL OLLAMA: llama3.2 + moondream ONLINE';
      } else {
        ollamaLabel.textContent = 'Ollama Offline';
        ollamaDot.className = 'meta-box-dot warn';
        ollamaStatusText.textContent = 'LOCAL OLLAMA: OFFLINE (FALLBACK MODE)';
      }
    } catch (err) {
      console.warn('Failed to load presets/status:', err);
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch('/api/samples');
      const samples = await res.json();
      sampleGrid.innerHTML = '';

      if (!samples || !samples.length) {
        sampleGrid.innerHTML = '<span class="dropzone-hint">No benchmark clips available</span>';
        return;
      }

      samples.forEach((s, idx) => {
        const btn = document.createElement('button');
        btn.className = 'sample-btn' + (idx === 0 ? ' active' : '');
        btn.innerHTML = `
          <span class="sample-name">${s.title}</span>
          <span class="sample-specs">${s.duration_s}s &bull; ${s.resolution}</span>
        `;
        btn.addEventListener('click', () => {
          document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          selectVideo(s);
        });
        sampleGrid.appendChild(btn);
      });

      if (samples.length > 0) {
        selectVideo(samples[0]);
      }
    } catch (err) {
      console.warn('Failed to load samples:', err);
    }
  }

  function handleFileSelected(e) {
    if (e.target.files.length) {
      uploadFile(e.target.files[0]);
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append('video', file);

    stageName.textContent = 'Uploading media...';
    progressCard.style.display = 'block';
    progressFill.style.width = '20%';
    progressPct.textContent = 'Upload';

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (data.success) {
        document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
        selectVideo(data);
        progressCard.style.display = 'none';
      } else {
        alert('Upload failed: ' + (data.error || 'unknown error'));
      }
    } catch (err) {
      alert('Upload error: ' + err.message);
      progressCard.style.display = 'none';
    }
  }

  function selectVideo(videoData) {
    selectedVideo = videoData;
    videoMeta.style.display = 'flex';
    metaFilename.textContent = videoData.filename || videoData.title;
    metaDuration.textContent = `${videoData.duration_s}s`;
    metaRes.textContent = videoData.resolution;
    metaSize.textContent = `${videoData.size_mb} MB`;

    // Load original video element
    inputVideo.src = videoData.media_url;
    inputVideo.load();

    generateBtn.disabled = false;
  }

  function switchView(view) {
    activeView = view;
    deckTabs.forEach(t => t.classList.toggle('active', t.dataset.view === view));

    if (view === 'subtitled') {
      playersStage.className = 'player-deck-stage single';
      outputView.style.display = 'flex';
      inputView.style.display = 'none';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'original') {
      playersStage.className = 'player-deck-stage single';
      outputView.style.display = 'none';
      inputView.style.display = 'flex';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'compare') {
      playersStage.className = 'player-deck-stage compare';
      outputView.style.display = 'flex';
      inputView.style.display = 'flex';
      syncPlayBtn.style.display = 'inline-flex';
    }
  }

  function toggleSyncPlay() {
    if (outputVideo.paused) {
      inputVideo.currentTime = outputVideo.currentTime;
      outputVideo.play();
      inputVideo.play();
    } else {
      outputVideo.pause();
      inputVideo.pause();
    }
  }

  async function startGeneration() {
    if (!selectedVideo || isGenerating) return;

    isGenerating = true;
    generateBtn.disabled = true;
    btnSpinner.style.display = 'inline-block';
    generateBtn.querySelector('.btn-text').textContent = 'Processing Pipeline...';

    // Show progress
    progressCard.style.display = 'block';
    progressFill.style.width = '5%';
    progressPct.textContent = '5%';
    stageName.textContent = 'Initializing pipeline...';
    terminalLogs.innerHTML = '';
    inspectorModule.style.display = 'none';

    const engine = document.querySelector('input[name="engine"]:checked').value;
    const preset = presetSelect.value;

    const payload = {
      input_video: selectedVideo.path,
      engine: engine,
      preset: preset,
      text_model: 'llama3.2',
      vision_model: 'moondream',
    };

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      currentJobId = data.job_id;
      pollJobStatus();
    } catch (err) {
      alert('Failed to start generation: ' + err.message);
      resetGenButton();
    }
  }

  function pollJobStatus() {
    if (pollInterval) clearInterval(pollInterval);

    pollInterval = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${currentJobId}`);
        const job = await res.json();

        // Update progress
        const pct = job.percent || 0;
        progressFill.style.width = `${pct}%`;
        progressPct.textContent = `${pct}%`;
        stageName.textContent = job.stage || 'Processing...';

        // Update logs
        if (job.logs && job.logs.length) {
          terminalLogs.innerHTML = job.logs.map(l => `<div>&gt; ${l.msg}</div>`).join('');
          terminalLogs.scrollTop = terminalLogs.scrollHeight;
        }

        if (job.status === 'completed') {
          clearInterval(pollInterval);
          handleJobCompleted(job.result);
        } else if (job.status === 'failed') {
          clearInterval(pollInterval);
          alert('Generation failed: ' + (job.error || 'Check telemetry logs'));
          resetGenButton();
        }
      } catch (err) {
        console.warn('Poll error:', err);
      }
    }, 800);
  }

  function handleJobCompleted(result) {
    resetGenButton();
    stageName.textContent = `Completed in ${result.elapsed_s}s`;
    progressFill.style.width = '100%';
    progressPct.textContent = '100%';

    // Load output video
    outputVideo.src = result.output_video_url;
    outputEmpty.style.display = 'none';
    outputVideo.load();

    // Enable download
    downloadBtn.href = result.output_video_url;
    downloadBtn.download = result.output_video_url.split('/').pop();
    downloadBtn.style.display = 'inline-flex';

    // Show inspector
    inspectorModule.style.display = 'block';

    // Direction mood
    const dir = result.direction || {};
    inspMood.textContent = (dir.mood || 'Refined').toUpperCase();

    // Palette swatches
    inspPalette.innerHTML = '';
    (dir.palette || ['#FFFFFF', '#de622b']).forEach(hex => {
      const sw = document.createElement('div');
      sw.className = 'swatch-box';
      sw.innerHTML = `<span class="swatch-pip" style="background-color: ${hex}"></span><span>${hex}</span>`;
      inspPalette.appendChild(sw);
    });

    // Validation stats
    const val = result.validation || {};
    funnelApplied.textContent = `${val.applied_count || 0} APPLIED V2`;
    funnelFallback.textContent = `${val.rejected_count || 0} FALLBACKS`;

    // Caption table
    renderCaptionTimeline(result.captions || []);
  }

  function renderCaptionTimeline(captions) {
    captionCount.textContent = `${captions.length} Captions`;
    captionTimeline.innerHTML = '';

    if (!captions.length) {
      captionTimeline.innerHTML = '<div style="padding: 16px; color: var(--muted); font-size: 11px;">Standard V3 baseline rendered.</div>';
      return;
    }

    captions.forEach(c => {
      const item = document.createElement('div');
      item.className = 'timeline-item';

      const role = c.role || 'SUPPORT';
      const lines = c.lines || [];
      const textPreview = lines.length ? lines.map(l => l.primary_font || '').join(' / ') : `Caption #${c.caption_id}`;

      item.innerHTML = `
        <span class="t-id">#${c.caption_id}</span>
        <span class="t-role ${role}">[${role}]</span>
        <span class="t-anchor">${c.anchor}</span>
        <span class="t-text" title="${textPreview}">${textPreview}</span>
        <span class="t-action">SEEK &bull; PLAY</span>
      `;

      item.addEventListener('click', () => {
        document.querySelectorAll('.timeline-item').forEach(i => i.style.backgroundColor = 'transparent');
        item.style.backgroundColor = 'var(--surface-light)';
        outputVideo.play();
        if (activeView === 'compare') inputVideo.play();
      });

      captionTimeline.appendChild(item);
    });
  }

  function resetGenButton() {
    isGenerating = false;
    generateBtn.disabled = false;
    btnSpinner.style.display = 'none';
    generateBtn.querySelector('.btn-text').textContent = 'Generate Subtitles';
  }

})();
