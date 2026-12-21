---
# the default layout is 'page'
icon: fas fa-info-circle
order: 6
toc: true
---

## Background

Hi!
I am Rishabh Sood, a highly motivated Software Developer / ML Engineer with a solid foundation in the field of Computer Science. Having garnered valuable experience at both Apple and Goldman Sachs, I currently contribute my skills as an Applied Scientist - II at Microsoft R&D. My expertise spans across the dynamic domains of Machine Learning, Artificial Intelligence, backend development and DevOps. Passionate about delivering swift, cost-effective technology solutions, I thrive on navigating new challenges in the ever-evolving landscape of computer science. With a steadfast mission to continually enhance my skills and contribute to groundbreaking technology, I am open to networking and enthusiastic about collaborating on future innovations in the tech industry.

## Career

<article id="microsoft">
  <header>
    <h3>Applied Scientist - II</h3>
    <a href="https://www.microsoft.com/"><img alt="" src="/assets/img/experience/microsoft.png"/>Microsoft R&D</a> • <small>May 2026 - Present</small> • <small>Hyderabad, India</small>
  </header>
  <div>
    <ul>
      <li><b>Large-Scale Sensitive Data Classification (Microsoft Purview):</b> Architected an in-house hybrid neuro-symbolic NER engine for an enterprise data classification service covering <b>29.5M DPU</b> across <b>∼7K enterprise tenants</b>, targeting <b>$17M+</b> in annual third-party licensing cost avoidance.
        <ul>
          <li>Designed a hierarchical inference architecture combining deterministic candidate generation, contextual feature extraction and selective neural disambiguation, outperforming OpenAI Privacy Filter on person-name recognition (<b>80.0% vs. 74.7% F1</b>) at <b>55×</b> its inference throughput on independent blind-set benchmarks.</li>
          <li>Optimized the quality-compute trade-off, achieving <b>17–30% lower P99 latency</b> and an estimated <b>19% reduction</b> in per-GB processing costs relative to the incumbent classification engine.</li>
          <li>More than doubled high-confidence person-name recall (<b>33.1% to 80.8%</b>) on real-world enterprise data while maintaining comparable precision.</li>
          <li>Designed and trained a unified multi-entity neural classifier spanning <b>11 sensitive entity types</b>, achieving <b>4.2×</b> higher medical entity precision, <b>3.1×</b> the baseline F<sub>0.5</sub> score and <b>90.7% fewer false positives</b> on blind-set evaluations.</li>
          <li>Developed an anchor-driven multilingual address recognition algorithm spanning <b>47 countries</b>, achieving a <b>20×</b> single-threaded detection speedup while improving high-confidence precision (<b>87.1% to 92.9%</b>) and recall (<b>46.4% to 66.0%</b>).</li>
          <li>Built reusable ML research infrastructure for large-scale data mining, model experimentation, automated regression evaluation and agentic research-to-production integration.</li>
        </ul>
      </li>
    </ul>
    <p><b>Tech Stack:</b> <code>C#</code>, <code>Python</code>, <code>PyTorch</code>, <code>ONNX Runtime</code>, <code>spaCy</code>, <code>Neuro-Symbolic AI</code>, <code>Named Entity Recognition</code>, <code>Feature Engineering</code>, <code>Multi-Task Learning</code>, <code>Model Optimization</code>, <code>High-Performance CPU Inference</code>.</p>
  </div>
</article>

<article id="apple">
  <header>
    <h3>Machine Learning Engineer</h3>
    <a href="https://www.apple.com/"><img alt="" class="apple" src="/assets/img/experience/apple.png"/>Apple</a> • <small>Jan 2024 - May 2026</small> • <small>Hyderabad, India</small>
  </header>
  <div>
    <ul>
      <li><b>Support App Chat (Generative Experience):</b> Engineered one of Apple’s first generative multi-turn conversational experiences, providing an instant 24/7 support channel for millions of users, with a modular architecture supporting tool invocation (warranty checks, scheduling) and strict response validation.
        <ul>
          <li>Architected a multi-agent orchestration layer with clearly defined interfaces, fallback strategies, and latency-aware routing; reduced <b>p95 latency by 75%</b> by replacing rule-based agents with a fine-tuned <b>Qwen-14B model</b>.</li>
          <li>Engineered a production-grade <b>RAG pipeline</b> grounded in proprietary knowledge sources, emphasizing correctness guarantees, hallucination mitigation, and schema-constrained outputs under high request throughput.</li>
          <li>Implemented safety and policy enforcement layers with runtime checks and fallback handling to ensure deterministic behavior and compliance across all generated responses.</li>
        </ul>
      </li>
      <li><b>Apple Developer Search:</b> Led geographical expansion to multiple regions/languages, optimizing storage costs by <b>90% (10x reduction)</b> via Solr/OpenSearch optimizations without compromising search quality.</li>
      <li><b>Knowledge Hub:</b> Architected a centralized ETL pipeline (MQs/APIs → Cleaning & Embedding → Vector/Graph DBs) with a custom plugin architecture, enabling dynamic pipeline composition and faster onboarding of new data sources.</li>
    </ul>
    <p><b>Tech Stack:</b> <code>Python</code>, <code>LLM Fine-tuning (Qwen)</code>, <code>RAG</code>, <code>GraphRAG</code>, <code>LangChain</code>, <code>Textgrad</code>, <code>MCP</code>, <code>Knowledge Graphs</code>, <code>FastAPI</code>, <code>Solr</code>, <code>OpenSearch</code>, <code>Neo4J</code>, <code>Docker</code>.</p>
  </div>
</article>

<article id="goldman">
  <header>
    <h3>Analyst</h3>
    <a href="https://www.goldmansachs.com/"><img alt="" class="goldman" src="/assets/img/experience/goldman.png"/>Goldman Sachs</a> • <small>Jul 2023 - Dec 2023</small> • <small>Hyderabad, India</small>
  </header>
  <div>
    <ul>
      <li><b>Infrastructure Migration:</b> Designed and implemented core components of a Kubernetes-based migration for the central App Store, enabling automated UAT and improved deployment reliability.</li>
      <li><b>Data Aggregator:</b> Architected a highly configurable system to automate Kubernetes job scheduling for data lake onboarding, significantly reducing manual overhead and infrastructure costs.</li>
    </ul>
    <p><b>Tech Stack:</b> <code>Java</code>, <code>Spring Boot</code>, <code>Kubernetes</code>, <code>Docker</code>, <code>GitLab CI/CD</code>, <code>Gherkin</code>, <code>Cypress</code>.</p>
  </div>
</article>

<article id="apple-intern">
  <header>
    <h3>Software Development Engineer (Intern)</h3>
    <a href="https://www.apple.com/"><img alt="" class="apple" src="/assets/img/experience/apple.png"/>Apple</a> • <small>Jan 2023 - Jun 2023</small> • <small>Hyderabad, India</small>
  </header>
  <div>
    <ul>
      <li><b>Intelligent Recommendation Service:</b> Developed a service using the dynamic Apple Support Knowledge Base (real-time sync), reducing response time from minutes to sub-second latency.</li>
      <li>Integrated generative responses and sentiment analysis to improve user support outcomes.</li>
      <li>Innovated a centralized Python package to reduce code redundancy across internal teams.</li>
    </ul>
    <p><b>Tech Stack:</b> <code>Python</code>, <code>PyPI Packaging</code>, <code>FastAPI</code>, <code>MongoDB</code>, <code>OpenSearch</code>, <code>Solr</code>, <code>Amazon EKS</code>.</p>
  </div>
</article>

<article id="goldman-intern">
  <header>
    <h3>Summer Analyst (Intern)</h3>
    <a href="https://www.goldmansachs.com/"><img alt="" class="goldman" src="/assets/img/experience/goldman.png"/>Goldman Sachs</a> • <small>Jun 2022 - Jul 2022</small> • <small>Bengaluru, India</small>
  </header>
  <div>
    <ul>
      <li><b>Emergency Notification Service:</b> Developed and deployed a global notification service, replacing a legacy 3rd party vendor solution to save <b>USD 35-40K/annum</b>.</li>
      <li>Designed the system for extensibility, allowing new regions to be onboarded via simple configuration changes.</li>
    </ul>
    <p><b>Tech Stack:</b> <code>Golang</code>, <code>Kubernetes</code>, <code>Prometheus</code>, <code>Grafana</code>, <code>BigQuery</code>, <code>Docker</code>.</p>
  </div>
</article>

## Education

<article id="georgia-tech">
  <header>
    <h3>M.S. Computer Science, Machine Learning Specialization</h3>
    <a href="https://www.gatech.edu/"><img alt="" class="gatech" src="/assets/img/experience/georgia-tech.png"/>Georgia Institute of Technology</a> • <small>2025 - Present</small>
  </header>
  <p><b>GPA:</b> 4.0/4.0</p>
</article>

<article id="thapar">
  <header>
    <h3>B.E. Computer Science & Engineering</h3>
    <a href="https://www.thapar.edu/"><img alt="" src="/assets/img/experience/thapar.png"/>Thapar Institute of Engineering & Technology</a> • <small>July 2019 - June 2023</small>
  </header>
  <p><b>GPA:</b> 9.92/10.0</p>
</article>

## Resume

Refer to [Linkedin](https://www.linkedin.com/in/rishabhsood2/) or [pdf](/assets/info/cv_rishabh.pdf).