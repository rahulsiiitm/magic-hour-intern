"""Canonical set of known acronyms used by the transcript normalizer.

Acronyms are grouped by domain for readability.  The final ``KNOWN_ACRONYMS``
frozenset is built at module-import time and is intentionally immutable.

To add new acronyms, append to the appropriate section (or create a new
section) and re-run the test suite.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Hardware & silicon
# ---------------------------------------------------------------------------
_HARDWARE: frozenset[str] = frozenset({
    "APU",    # Accelerated Processing Unit
    "ARM",    # Advanced RISC Machine
    "ASIC",   # Application-Specific Integrated Circuit
    "BIOS",   # Basic Input/Output System
    "BMC",    # Baseboard Management Controller
    "CPU",    # Central Processing Unit
    "DDR",    # Double Data Rate (RAM type)
    "DMA",    # Direct Memory Access
    "DRAM",   # Dynamic RAM
    "ECC",    # Error-Correcting Code (memory)
    "FPGA",   # Field-Programmable Gate Array
    "FPS",    # Frames Per Second
    "GPU",    # Graphics Processing Unit
    "GTX",    # NVIDIA GeForce GTX product line
    "HBM",    # High Bandwidth Memory
    "HDD",    # Hard Disk Drive
    "HDMI",   # High-Definition Multimedia Interface
    "HDR",    # High Dynamic Range
    "LCD",    # Liquid Crystal Display
    "LED",    # Light-Emitting Diode
    "LPDDR",  # Low-Power DDR
    "MCU",    # Microcontroller Unit
    "NVMe",   # Non-Volatile Memory Express
    "OLED",   # Organic LED
    "PCB",    # Printed Circuit Board
    "PCIe",   # Peripheral Component Interconnect Express
    "PSU",    # Power Supply Unit
    "RAM",    # Random Access Memory
    "RISC",   # Reduced Instruction Set Computing
    "ROM",    # Read-Only Memory
    "RTX",    # NVIDIA GeForce RTX product line
    "SATA",   # Serial ATA
    "SOC",    # System-on-Chip (also written SoC)
    "SRAM",   # Static RAM
    "SSD",    # Solid-State Drive
    "TDP",    # Thermal Design Power
    "TPU",    # Tensor Processing Unit (Google)
    "UEFI",   # Unified Extensible Firmware Interface
    "USB",    # Universal Serial Bus
    "VGA",    # Video Graphics Array
    "VRAM",   # Video RAM
    "XEON",   # Intel Xeon processor brand
})

# ---------------------------------------------------------------------------
# Networking & connectivity
# ---------------------------------------------------------------------------
_NETWORKING: frozenset[str] = frozenset({
    "ARP",    # Address Resolution Protocol
    "BGP",    # Border Gateway Protocol
    "CDN",    # Content Delivery Network
    "DHCP",   # Dynamic Host Configuration Protocol
    "DNS",    # Domain Name System
    "DoS",    # Denial of Service
    "DDoS",   # Distributed Denial of Service
    "FTP",    # File Transfer Protocol
    "HTTP",   # HyperText Transfer Protocol
    "HTTPS",  # HTTP Secure
    "ICMP",   # Internet Control Message Protocol
    "IoT",    # Internet of Things
    "IP",     # Internet Protocol
    "ISP",    # Internet Service Provider
    "LAN",    # Local Area Network
    "MAC",    # Media Access Control
    "MTU",    # Maximum Transmission Unit
    "NAT",    # Network Address Translation
    "NFC",    # Near-Field Communication
    "OSI",    # Open Systems Interconnection
    "P2P",    # Peer-to-Peer
    "QoS",    # Quality of Service
    "RPC",    # Remote Procedure Call
    "SFTP",   # SSH File Transfer Protocol
    "SMB",    # Server Message Block
    "SMTP",   # Simple Mail Transfer Protocol
    "SNMP",   # Simple Network Management Protocol
    "SSH",    # Secure Shell
    "SSL",    # Secure Sockets Layer
    "TCP",    # Transmission Control Protocol
    "TLS",    # Transport Layer Security
    "TTL",    # Time To Live
    "UDP",    # User Datagram Protocol
    "URL",    # Uniform Resource Locator
    "VPN",    # Virtual Private Network
    "WAN",    # Wide Area Network
    "WebRTC", # Web Real-Time Communication
    "WiFi",   # Wireless Fidelity (informal)
    "WLAN",   # Wireless LAN
    "WSS",    # WebSocket Secure
})

# ---------------------------------------------------------------------------
# Software & programming
# ---------------------------------------------------------------------------
_SOFTWARE: frozenset[str] = frozenset({
    "ABI",    # Application Binary Interface
    "ACL",    # Access Control List
    "ADT",    # Abstract Data Type
    "API",    # Application Programming Interface
    "AST",    # Abstract Syntax Tree
    "CI",     # Continuous Integration
    "CLI",    # Command-Line Interface
    "CORS",   # Cross-Origin Resource Sharing
    "CRUD",   # Create Read Update Delete
    "CSV",    # Comma-Separated Values
    "DB",     # Database
    "DOM",    # Document Object Model
    "DRY",    # Don't Repeat Yourself
    "DSL",    # Domain-Specific Language
    "EOF",    # End of File
    "FIFO",   # First In First Out
    "GC",     # Garbage Collector / Garbage Collection
    "GUI",    # Graphical User Interface
    "HTML",   # HyperText Markup Language
    "IDE",    # Integrated Development Environment
    "JSON",   # JavaScript Object Notation
    "JWT",    # JSON Web Token
    "LIFO",   # Last In First Out
    "OOP",    # Object-Oriented Programming
    "ORM",    # Object-Relational Mapping
    "OS",     # Operating System
    "PR",     # Pull Request
    "REST",   # Representational State Transfer
    "REPL",   # Read-Eval-Print Loop
    "SDK",    # Software Development Kit
    "SOLID",  # Software design principles acronym
    "SQL",    # Structured Query Language
    "TDD",    # Test-Driven Development
    "UI",     # User Interface
    "URI",    # Uniform Resource Identifier
    "UTF",    # Unicode Transformation Format
    "UUID",   # Universally Unique Identifier
    "VM",     # Virtual Machine
    "WASM",   # WebAssembly
    "XML",    # eXtensible Markup Language
    "YAML",   # YAML Ain't Markup Language
})

# ---------------------------------------------------------------------------
# AI / ML / Data science
# ---------------------------------------------------------------------------
_AI_ML: frozenset[str] = frozenset({
    "AGI",    # Artificial General Intelligence
    "AI",     # Artificial Intelligence
    "AUC",    # Area Under the Curve
    "BERT",   # Bidirectional Encoder Representations from Transformers
    "CNN",    # Convolutional Neural Network
    "CV",     # Computer Vision
    "DL",     # Deep Learning
    "EM",     # Expectation-Maximization
    "ELU",    # Exponential Linear Unit
    "GAN",    # Generative Adversarial Network
    "GNN",    # Graph Neural Network
    "GPT",    # Generative Pre-trained Transformer
    "GRU",    # Gated Recurrent Unit
    "KNN",    # K-Nearest Neighbors
    "LLM",    # Large Language Model
    "LSTM",   # Long Short-Term Memory
    "MAE",    # Mean Absolute Error
    "ML",     # Machine Learning
    "MLP",    # Multi-Layer Perceptron
    "MSE",    # Mean Squared Error
    "NLP",    # Natural Language Processing
    "NPU",    # Neural Processing Unit
    "OCR",    # Optical Character Recognition
    "PCA",    # Principal Component Analysis
    "RAG",    # Retrieval-Augmented Generation
    "RLHF",   # Reinforcement Learning from Human Feedback
    "RNN",    # Recurrent Neural Network
    "ROC",    # Receiver Operating Characteristic
    "SGD",    # Stochastic Gradient Descent
    "SLM",    # Small Language Model
    "SVM",    # Support Vector Machine
    "TTS",    # Text-to-Speech
    "VAE",    # Variational Autoencoder
    "VLM",    # Vision-Language Model
    "XAI",    # Explainable AI
})

# ---------------------------------------------------------------------------
# Cloud & DevOps
# ---------------------------------------------------------------------------
_CLOUD_DEVOPS: frozenset[str] = frozenset({
    "AWS",    # Amazon Web Services
    "AZ",     # Azure (informal)
    "CD",     # Continuous Delivery / Deployment
    "CF",     # CloudFormation / Cloudflare (context-dependent)
    "CICD",   # CI/CD pipeline (spoken as one word)
    "ECS",    # Elastic Container Service (AWS)
    "EKS",    # Elastic Kubernetes Service (AWS)
    "GCP",    # Google Cloud Platform
    "GKE",    # Google Kubernetes Engine
    "IAM",    # Identity and Access Management
    "IaC",    # Infrastructure as Code
    "K8s",    # Kubernetes
    "PaaS",   # Platform as a Service
    "S3",     # Simple Storage Service (AWS)
    "SaaS",   # Software as a Service
    "SLA",    # Service-Level Agreement
    "SLO",    # Service-Level Objective
    "SNS",    # Simple Notification Service (AWS)
    "SQS",    # Simple Queue Service (AWS)
    "TF",     # Terraform (informal)
    "VPC",    # Virtual Private Cloud
})

# ---------------------------------------------------------------------------
# Audio / video / media production
# ---------------------------------------------------------------------------
_MEDIA: frozenset[str] = frozenset({
    "AAC",    # Advanced Audio Coding
    "AV1",    # AOMedia Video 1 codec
    "AVC",    # Advanced Video Coding (H.264)
    "BWF",    # Broadcast Wave Format
    "DAW",    # Digital Audio Workstation
    "DCP",    # Digital Cinema Package
    "DTS",    # Dolby / Digital Theater Systems audio
    "EQ",     # Equalizer
    "FLAC",   # Free Lossless Audio Codec
    "HLS",    # HTTP Live Streaming
    "LUFS",   # Loudness Units relative to Full Scale
    "MP3",    # MPEG-1 Audio Layer III
    "MP4",    # MPEG-4 container
    "NLE",    # Non-Linear Editor
    "OGG",    # Ogg container format
    "OPUS",   # Opus audio codec
    "PCM",    # Pulse-Code Modulation
    "SDR",    # Standard Dynamic Range
    "SNR",    # Signal-to-Noise Ratio
    "SPL",    # Sound Pressure Level
    "SRT",    # SubRip Subtitle format
    "VBR",    # Variable Bit Rate
    "VTT",    # WebVTT subtitle format
    "WAV",    # Waveform Audio File Format
})

# ---------------------------------------------------------------------------
# General / business / education
# ---------------------------------------------------------------------------
_GENERAL: frozenset[str] = frozenset({
    "B2B",    # Business-to-Business
    "B2C",    # Business-to-Consumer
    "CEO",    # Chief Executive Officer
    "CFO",    # Chief Financial Officer
    "CTO",    # Chief Technology Officer
    "ETA",    # Estimated Time of Arrival
    "FAQ",    # Frequently Asked Questions
    "GDP",    # Gross Domestic Product
    "HR",     # Human Resources
    "IPO",    # Initial Public Offering
    "KPI",    # Key Performance Indicator
    "MVP",    # Minimum Viable Product / Most Valuable Player
    "NDA",    # Non-Disclosure Agreement
    "PM",     # Product / Project Manager
    "POC",    # Proof of Concept
    "QA",     # Quality Assurance
    "ROI",    # Return on Investment
    "SME",    # Subject Matter Expert
    "TBD",    # To Be Determined
    "TL",     # Team Lead
    "UX",     # User Experience
})

# ---------------------------------------------------------------------------
# Public export  –  union of all domain sets
# ---------------------------------------------------------------------------
KNOWN_ACRONYMS: frozenset[str] = (
    _HARDWARE
    | _NETWORKING
    | _SOFTWARE
    | _AI_ML
    | _CLOUD_DEVOPS
    | _MEDIA
    | _GENERAL
)

__all__ = ["KNOWN_ACRONYMS"]
