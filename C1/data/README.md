# C1 data and model

The notebook loads the [OPUS-100 en–ur dataset](https://huggingface.co/datasets/Helsinki-NLP/opus-100) and the [Helsinki-NLP MarianMT model](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur). The dataset card lists its license as unknown. MarianMT's model card lists Apache 2.0.

For an offline run, save the [official English–Urdu archive](https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-en-ur-v1.0.tar.gz) here as `opus-100-corpus-en-ur-v1.0.tar.gz` or set `OPUS100_ARCHIVE` to its local path. Set `MARIAN_MODEL` to the path of the locally downloaded model and tokenizer. The [public model mirror](https://modelscope.cn/models/Helsinki-NLP/opus-mt-en-ur) can supply the same model files where Hugging Face downloads are unavailable. Keep the original data and model files outside version control.

Cite Zhang, Williams, Titov and Sennrich (ACL 2020), [doi:10.18653/v1/2020.acl-main.148](https://doi.org/10.18653/v1/2020.acl-main.148).

SHA-256 values for the local run are 5E6DFE7BB1C956B37594A2B81213DDE5F7DBA1C0E49ECCCDEBCB4AA73AF23711 (OPUS archive) and A4AE1C1CF245DCCBE12F62EA752A3643AA91913A24D5FD77692ACF4BCCEFEF1C (MarianMT PyTorch weights).
