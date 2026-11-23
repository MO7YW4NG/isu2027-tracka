FROM isu-challenge-base

# The system under test that guides the appearance search (Qwen2.5-VL-3B-Instruct), pinned revision,
# downloaded at build time into a plain folder: the evaluation is offline, read-only and unprivileged.
RUN hf download Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
      --local-dir /opt/models/qwen25vl3b \
 && test -f /opt/models/qwen25vl3b/config.json && test -f /opt/models/qwen25vl3b/preprocessor_config.json \
 && rm -rf /opt/models/qwen25vl3b/.cache "$HF_HOME/xet" "$HF_HOME/hub" \
 && chmod -R a+rX /opt/models \
 && du -sh /opt/models/qwen25vl3b

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ISU_QWEN=/opt/models/qwen25vl3b
