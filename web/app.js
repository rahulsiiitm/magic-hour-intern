// Magic Hour Subtitle Studio — Frontend Controller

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
  const samplePills = document.getElementById('sample-pills');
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

  const playersWrap = document.getElementById('players-wrap');
  const outputSlot = document.getElementById('output-slot');
  const inputSlot = document.getElementById('input-slot');
  const outputVideo = document.getElementById('output-video');
  const inputVideo = document.getElementById('input-video');
  const outputPlaceholder = document.getElementById('output-placeholder');
  const syncPlayBtn = document.getElementById('sync-play-btn');
  const downloadBtn = document.getElementById('download-btn');
  const deckTabs = document.querySelectorAll('.deck-tab');

  const inspectorDeck = document.getElementById('inspector-deck');
  const inspMood = document.getElementById('insp-mood');
  const inspPalette = document.getElementById('insp-palette');
  const inspFonts = document.getElementById('insp-fonts');
  const funnelApplied = document.getElementById('funnel-applied');
  const funnelFallback = document.getElementById('funnel-fallback');
  const captionCount = document.getElementById('caption-count');
  const captionTimeline = document.getElementById('caption-timeline');

  const ollamaVal = document.getElementById('ollama-val');
  const ollamaStatusDot = document.querySelector('#ollama-status .status-dot');

  // Initialize
  init();

  async function init() {
    setupEventListeners();
    await loadPresetsAndStatus();
    await loadSamples();
  }

  function setupEventListeners() {
    // Dropzone triggers
    dropzone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelected);

    // Drag & Drop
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

    // Engine options toggle styling
    document.querySelectorAll('.engine-option input').forEach(radio => {
      radio.addEventListener('change', () => {
        document.querySelectorAll('.engine-option').forEach(o => o.classList.remove('active'));
        radio.closest('.engine-option').classList.add('active');
      });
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
        ollamaVal.textContent = 'Active (llama3.2 + moondream)';
        ollamaStatusDot.className = 'status-dot';
      } else {
        ollamaVal.textContent = 'Offline (Fallback Mode)';
        ollamaStatusDot.className = 'status-dot warn';
      }
    } catch (err) {
      console.warn('Failed to load presets/status:', err);
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch('/api/samples');
      const samples = await res.json();
      samplePills.innerHTML = '';

      if (!samples || !samples.length) {
        samplePills.innerHTML = '<span class="dropzone-hint">No benchmark clips found</span>';
        return;
      }

      samples.forEach((s, idx) => {
        const pill = document.createElement('button');
        pill.className = 'sample-pill' + (idx === 0 ? ' active' : '');
        pill.textContent = s.title;
        pill.title = `${s.duration_s}s • ${s.resolution}`;
        pill.addEventListener('click', () => {
          document.querySelectorAll('.sample-pill').forEach(p => p.classList.remove('active'));
          pill.classList.add('active');
          selectVideo(s);
        });
        samplePills.appendChild(pill);
      });

      // Select first sample by default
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

    stageName.textContent = 'Uploading video...';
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
        document.querySelectorAll('.sample-pill').forEach(p => p.classList.remove('active'));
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
    videoMeta.style.display = 'block';
    metaFilename.textContent = videoData.filename || videoData.title;
    metaDuration.textContent = `${videoData.duration_s}s`;
    metaRes.textContent = videoData.resolution;
    metaSize.textContent = `${videoData.size_mb} MB`;

    // Load into original video element
    inputVideo.src = videoData.media_url;
    inputVideo.load();

    generateBtn.disabled = false;
  }

  function switchView(view) {
    activeView = view;
    deckTabs.forEach(t => t.classList.toggle('active', t.dataset.view === view));

    if (view === 'subtitled') {
      playersWrap.className = 'players-container single-mode';
      outputSlot.style.display = 'flex';
      inputSlot.style.display = 'none';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'original') {
      playersWrap.className = 'players-container single-mode';
      outputSlot.style.display = 'none';
      inputSlot.style.display = 'flex';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'compare') {
      playersWrap.className = 'players-container compare-mode';
      outputSlot.style.display = 'flex';
      inputSlot.style.display = 'flex';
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

    // Show progress UI
    progressCard.style.display = 'block';
    progressFill.style.width = '5%';
    progressPct.textContent = '5%';
    stageName.textContent = 'Initializing pipeline...';
    terminalLogs.innerHTML = '';
    inspectorDeck.style.display = 'none';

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
          terminalLogs.innerHTML = job.logs.map(l => `<p>&gt; ${l.msg}</p>`).join('');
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
    outputPlaceholder.style.display = 'none';
    outputVideo.load();

    // Enable download
    downloadBtn.href = result.output_video_url;
    downloadBtn.download = result.output_video_url.split('/').pop();
    downloadBtn.style.display = 'inline-flex';

    // Show inspector
    inspectorDeck.style.display = 'flex';

    // Populate Direction
    const dir = result.direction || {};
    inspMood.textContent = dir.mood || 'restrained & modern';

    // Palette swatches
    inspPalette.innerHTML = '';
    (dir.palette || ['#FFFFFF', '#3B82F6']).forEach(hex => {
      const sw = document.createElement('div');
      sw.className = 'swatch-pill';
      sw.innerHTML = `<span class="swatch-color" style="background-color: ${hex}"></span><span>${hex}</span>`;
      inspPalette.appendChild(sw);
    });

    // Fonts
    inspFonts.innerHTML = '';
    const fonts = dir.fonts && dir.fonts.length ? dir.fonts : ['Abril Fatface', 'Inter'];
    fonts.forEach(f => {
      const tag = document.createElement('span');
      tag.className = 'font-tag';
      tag.textContent = f.replace(/library_/g, '').replace(/_/g, ' ');
      inspFonts.appendChild(tag);
    });

    // Funnel stats
    const val = result.validation || {};
    funnelApplied.textContent = `${val.applied_count || 0} Applied V2`;
    funnelFallback.textContent = `${val.rejected_count || 0} Fallbacks V3`;

    // Caption timeline
    renderCaptionTimeline(result.captions || []);
  }

  function renderCaptionTimeline(captions) {
    captionCount.textContent = `${captions.length} Captions`;
    captionTimeline.innerHTML = '';

    if (!captions.length) {
      captionTimeline.innerHTML = '<div class="timeline-hint">Standard V3 mode rendered without contextual inspection</div>';
      return;
    }

    captions.forEach(c => {
      const card = document.createElement('div');
      card.className = 'caption-card';

      const role = c.role || 'SUPPORT';
      const roleBadge = `<span class="caption-role-badge ${role}">${role}</span>`;
      const anchorBadge = `<span style="color: var(--accent-cyan)">[${c.anchor}]</span>`;

      // Build lines preview
      let lineHtml = '';
      (c.lines || []).forEach(l => {
        lineHtml += `<div class="caption-text-preview" style="color: ${l.primary_color || '#FFFFFF'}">${l.primary_font || ''}</div>`;
      });

      card.innerHTML = `
        <div class="caption-meta-row">
          <span class="caption-id">#${c.caption_id}</span>
          <div>${roleBadge} ${anchorBadge}</div>
        </div>
        ${lineHtml}
        <div class="caption-details-row">
          <span>Animation: ${c.animation || 'none'}</span>
          <span>Status: ${c.status || 'applied'}</span>
        </div>
      `;

      // Click card to seek video player
      card.addEventListener('click', () => {
        document.querySelectorAll('.caption-card').forEach(cc => cc.style.borderColor = 'var(--border-subtle)');
        card.style.borderColor = 'var(--accent-primary)';
        // Seek to estimated time or play
        outputVideo.play();
        if (activeView === 'compare') inputVideo.play();
      });

      captionTimeline.appendChild(card);
    });
  }

  function resetGenButton() {
    isGenerating = false;
    generateBtn.disabled = false;
    btnSpinner.style.display = 'none';
    generateBtn.querySelector('.btn-text').textContent = 'Generate Subtitles';
  }

})();
