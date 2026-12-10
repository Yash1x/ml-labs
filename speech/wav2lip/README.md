# wav2lip (вендоринг)

Код модели Wav2Lip (`models/`) и детектора лиц S3FD (`face_detection/`) из
https://github.com/Rudrabha/Wav2Lip (зеркало https://huggingface.co/camenduru/Wav2Lip).
Лицензия Wav2Lip — только для некоммерческого/исследовательского использования.

Правки: `models/__init__.py` импортирует только Wav2Lip; путь к весам S3FD берётся из `S3FD_PATH`.
Вычисление мел-спектрограммы и сама генерация — в `speech/avatar.py`.
