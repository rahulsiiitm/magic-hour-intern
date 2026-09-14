// Magic Hour Subtitle Studio — Single Viewport Controller with Auto-Resume & Cancellation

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

  const formatSelect = document.getElementById('format-select');
  const presetSelect = document.getElementById('preset-select');
  const generateBtn = document.getElementById('generate-btn');
  const cancelBtn = document.getElementById('cancel-btn');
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
  const deckTabs = document.querySelectorAll('.stage-tab');

  const inspMood = document.getElementById('insp-mood');
  const inspPalette = document.getElementById('insp-palette');
  const funnelApplied = document.getElementById('funnel-applied');
  const funnelFallback = document.getElementById('funnel-fallback');
  const captionCount = document.getElementById('caption-count');
  const captionTimeline = document.getElementById('caption-timeline');

  const ollamaDot = document.getElementById('ollama-dot');
  const ollamaLabel = document.getElementById('ollama-label');
  const themeToggle = document.getElementById('theme-toggle');
  const themeLabel = document.getElementById('theme-label');

  // Initialize
  init();

  async function init() {
    updateThemeControl();
    setupEventListeners();
    await loadPresetsAndStatus();
    await loadSamples();
    await checkActiveJob();
  }

  function setupEventListeners() {
    themeToggle.addEventListener('click', toggleTheme);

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

    // Cancel click
    cancelBtn.addEventListener('click', cancelCurrentJob);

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

  function toggleTheme() {
    const nextTheme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = nextTheme;
    try {
      localStorage.setItem('magic-hour-theme', nextTheme);
    } catch (_) {
      // Theme still applies for this session when storage is unavailable.
    }
    updateThemeControl();
  }

  function updateThemeControl() {
    const isDark = document.documentElement.dataset.theme === 'dark';
    themeToggle.setAttribute('aria-pressed', String(isDark));
    themeToggle.setAttribute('aria-label', `Switch to ${isDark ? 'light' : 'dark'} theme`);
    themeLabel.textContent = isDark ? 'Light' : 'Dark';
  }

  // Auto-detect active backend task after page reload
  async function checkActiveJob() {
    try {
      const res = await fetch('/api/active-job');
      const data = await res.json();

      if (data.active && data.job) {
        const job = data.job;
        currentJobId = job.job_id;
        isGenerating = true;

        generateBtn.disabled = true;
        btnSpinner.style.display = 'inline-block';
        generateBtn.querySelector('.btn-text').textContent = 'Processing...';
        cancelBtn.style.display = 'inline-flex';
        cancelBtn.disabled = false;
        cancelBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg> Cancel`;

        if (job.params && job.params.input_video) {
          const fn = job.params.input_video.split(/[/\\]/).pop();
          videoMeta.style.display = 'flex';
          metaFilename.textContent = fn;
        }

        progressCard.style.display = 'block';
        progressFill.style.backgroundColor = 'var(--sky)';
        progressFill.style.width = `${job.percent || 5}%`;
        progressPct.textContent = `${job.percent || 5}%`;
        stageName.innerHTML = `<span class="live-pulse"></span> ${escapeHtml(job.stage_detail || job.stage || 'Processing in background...')}`;

        if (job.logs && job.logs.length) {
          renderLogs(job.logs);
        }

        terminalLogs.innerHTML += `<div class="log-line"><span class="log-time">${new Date().toLocaleTimeString()}</span><span class="log-tag log-tag-system">[SYS]</span><span class="log-text">Reconnected to active background pipeline session.</span></div>`;
        pollJobStatus();
      } else if (!data.active && data.recent_job && data.recent_job.result) {
        // Load recent completed job if available
        handleJobCompleted(data.recent_job.result);
      }
    } catch (err) {
      console.warn('Check active job error:', err);
    }
  }

  async function cancelCurrentJob() {
    if (!currentJobId) return;
    cancelBtn.disabled = true;
    cancelBtn.innerHTML = `<span class="spinner" style="border-top-color:#fff; width:9px; height:9px; display:inline-block;"></span> Cancelling...`;

    try {
      const res = await fetch(`/api/jobs/${currentJobId}/cancel`, { method: 'POST' });
      const data = await res.json();
      stageName.textContent = 'Cancelled by user';
      progressFill.style.backgroundColor = '#ef4444';
      terminalLogs.innerHTML += `<div class="log-line"><span class="log-time">${new Date().toLocaleTimeString()}</span><span class="log-tag log-tag-cancel">[CANCEL]</span><span class="log-text">Pipeline abort signal delivered. Pipeline halted.</span></div>`;
      terminalLogs.scrollTop = terminalLogs.scrollHeight;
      clearInterval(pollInterval);
      setTimeout(resetGenButton, 800);
    } catch (err) {
      alert('Failed to cancel job: ' + err.message);
      cancelBtn.disabled = false;
      cancelBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg> Cancel`;
    }
  }

  async function loadPresetsAndStatus() {
    try {
      const res = await fetch('/api/presets');
      const data = await res.json();

      if (data.formats && data.formats.length && formatSelect) {
        formatSelect.innerHTML = '';
        data.formats.forEach(f => {
          const opt = document.createElement('option');
          opt.value = f.id;
          opt.textContent = `${f.label}`;
          formatSelect.appendChild(opt);
        });
      }

      if (data.presets && data.presets.length) {
        presetSelect.innerHTML = '';
        data.presets.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.id;
          opt.textContent = `${p.label}`;
          presetSelect.appendChild(opt);
        });
      }

      if (data.ollama && data.ollama.available) {
        ollamaLabel.textContent = 'Ollama Active';
        ollamaDot.className = 'status-dot';
      } else {
        ollamaLabel.textContent = 'Ollama Offline';
        ollamaDot.className = 'status-dot warn';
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
        sampleGrid.innerHTML = '<span style="font-size: 10px; color: var(--text-muted)">No benchmark clips</span>';
        return;
      }

      samples.forEach((s, idx) => {
        const chip = document.createElement('button');
        chip.className = 'sample-chip' + (idx === 0 ? ' active' : '');
        chip.innerHTML = `
          <span class="sample-chip-title">${s.title}</span>
          <span class="sample-chip-meta">${s.duration_s}s • ${s.resolution}</span>
        `;
        chip.addEventListener('click', () => {
          document.querySelectorAll('.sample-chip').forEach(b => b.classList.remove('active'));
          chip.classList.add('active');
          selectVideo(s);
        });
        sampleGrid.appendChild(chip);
      });

      if (samples.length > 0 && !selectedVideo) {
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
        document.querySelectorAll('.sample-chip').forEach(b => b.classList.remove('active'));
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

    inputVideo.src = videoData.media_url;
    inputVideo.load();

    generateBtn.disabled = false;
  }

  function switchView(view) {
    activeView = view;
    deckTabs.forEach(t => t.classList.toggle('active', t.dataset.view === view));

    if (view === 'subtitled') {
      playersStage.className = 'stage-canvas single';
      outputView.style.display = 'flex';
      inputView.style.display = 'none';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'original') {
      playersStage.className = 'stage-canvas single';
      outputView.style.display = 'none';
      inputView.style.display = 'flex';
      syncPlayBtn.style.display = 'none';
    } else if (view === 'compare') {
      playersStage.className = 'stage-canvas compare';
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
    generateBtn.querySelector('.btn-text').textContent = 'Processing...';
    cancelBtn.style.display = 'inline-flex';
    cancelBtn.disabled = false;
    cancelBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg> Cancel`;

    progressCard.style.display = 'block';
    progressFill.style.backgroundColor = 'var(--sky)';
    progressFill.style.width = '5%';
    progressPct.textContent = '5%';
    stageName.textContent = 'Initializing...';
    terminalLogs.innerHTML = '';

    const engine = document.querySelector('input[name="engine"]:checked').value;
    const preset = presetSelect.value;
    const contentFormat = formatSelect ? formatSelect.value : 'auto';

    const payload = {
      input_video: selectedVideo.path,
      engine: engine,
      preset: preset,
      content_format: contentFormat,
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

  function renderLogs(logs) {
    terminalLogs.innerHTML = logs.map(l => {
      const time = l.time_str || (l.time ? new Date(l.time * 1000).toLocaleTimeString() : '');
      const tag = l.tag || 'SYS';
      const tagClass = 'log-tag-' + tag.toLowerCase();
      return `<div class="log-line"><span class="log-time">${time}</span><span class="log-tag ${tagClass}">[${tag}]</span><span class="log-text">${escapeHtml(l.msg)}</span></div>`;
    }).join('');
    terminalLogs.scrollTop = terminalLogs.scrollHeight;
  }

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function pollJobStatus() {
    if (pollInterval) clearInterval(pollInterval);

    pollInterval = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${currentJobId}`);
        if (!res.ok) {
          if (res.status === 404) {
            clearInterval(pollInterval);
            resetGenButton();
          }
          return;
        }
        const job = await res.json();

        const pct = job.percent || 0;
        progressFill.style.width = `${pct}%`;
        progressPct.textContent = `${pct}%`;

        if (job.status === 'running' || job.status === 'queued') {
          stageName.innerHTML = `<span class="live-pulse"></span> ${escapeHtml(job.stage_detail || job.stage || 'Processing...')}`;
        } else {
          stageName.textContent = job.stage_detail || job.stage || 'Ready';
        }

        if (job.logs && job.logs.length) {
          renderLogs(job.logs);
        }

        if (job.status === 'completed') {
          clearInterval(pollInterval);
          handleJobCompleted(job.result);
        } else if (job.status === 'cancelled') {
          clearInterval(pollInterval);
          stageName.textContent = 'Pipeline cancelled';
          progressFill.style.backgroundColor = '#ef4444';
          resetGenButton();
        } else if (job.status === 'failed') {
          clearInterval(pollInterval);
          stageName.textContent = 'Pipeline failed';
          progressFill.style.backgroundColor = '#ef4444';
          alert('Generation failed: ' + (job.error || 'Check logs'));
          resetGenButton();
        }
      } catch (err) {
        console.warn('Poll error:', err);
      }
    }, 350);
  }

  function handleJobCompleted(result) {
    resetGenButton();
    stageName.textContent = `Done in ${result.elapsed_s}s`;
    progressFill.style.width = '100%';
    progressPct.textContent = '100%';

    outputVideo.src = result.output_video_url;
    outputEmpty.style.display = 'none';
    outputVideo.load();

    downloadBtn.href = result.output_video_url;
    downloadBtn.download = result.output_video_url.split('/').pop();
    downloadBtn.style.display = 'inline-flex';

    const dir = result.direction || {};
    const fmt = (result.diagnostics && (result.diagnostics.content_format || (result.diagnostics.content_profile && result.diagnostics.content_profile.primary_format))) || '';
    inspMood.textContent = (fmt ? `${fmt} • ${dir.mood || 'Restrained'}` : (dir.mood || 'Restrained')).toUpperCase();

    inspPalette.innerHTML = '';
    (dir.palette || ['#FFFFFF', '#B11313']).forEach(hex => {
      const sw = document.createElement('span');
      sw.className = 'swatch-pip';
      sw.innerHTML = `<span class="color-dot" style="background-color: ${hex}"></span>${hex}`;
      inspPalette.appendChild(sw);
    });

    const val = result.validation || {};
    funnelApplied.textContent = `${val.applied_count || 0} APPLIED`;
    funnelFallback.textContent = `${val.rejected_count || 0} FALLBACKS`;

    renderCaptionTimeline(result.captions || []);
  }

  function renderCaptionTimeline(captions) {
    captionCount.textContent = `${captions.length} Lines`;
    captionTimeline.innerHTML = '';

    if (!captions.length) {
      captionTimeline.innerHTML = '<div style="padding: 16px; color: var(--text-muted); font-size: 11px; text-align: center;">Profile-routed production template generated.</div>';
      return;
    }

    captions.forEach(c => {
      const item = document.createElement('div');
      item.className = 'timeline-entry';

      const role = c.role || 'SUPPORT';
      const lines = c.lines || [];
      const textPreview = lines.length ? lines.map(l => l.primary_font || '').join(' / ') : `Caption #${c.caption_id}`;

      item.innerHTML = `
        <div class="entry-head">
          <span class="entry-id">#${c.caption_id}</span>
          <span class="entry-role ${role}">${role}</span>
        </div>
        <div class="entry-text" title="${textPreview}">${textPreview}</div>
        <div class="entry-foot">
          <span>${c.anchor}</span>
          <span style="color: var(--sky);">SEEK</span>
        </div>
      `;

      item.addEventListener('click', () => {
        document.querySelectorAll('.timeline-entry').forEach(i => i.style.backgroundColor = 'transparent');
        item.style.backgroundColor = 'var(--bg-hover)';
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
    cancelBtn.style.display = 'none';
    cancelBtn.disabled = false;
  }

})();
