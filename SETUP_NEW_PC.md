# 다른 PC에서 이어서 작업하기

- 작성일: 2026-11-29 (4단계 완료, 동결 1 기록 뒤, 5단계 시작 전)
- 대상: 이 저장소를 새 PC에 clone해서 5단계부터 이어 가는 경우
- 아래 명령은 기존 PC의 설정과 상세 명세 4.2·7.1을 근거로 정리한 순서다. 새 PC에서 실제 실행한 기록은 아직 없다.
- 프로젝트 개요는 [README.md](README.md)에, 상세 요구사항과 진행 기록은 [SPEC.md](SPEC.md)에 있다. 기존 파일이 인용하는 ‘README N절’은 `SPEC.md`의 같은 절을 가리킨다.

## 0. 먼저 설치할 것

- **GPU:** RTX 50 계열과 최신 NVIDIA 드라이버. 기존 PC는 RTX 5060이고, 환경 점검(`scripts/check_env.py`)이 CUDA 13.0과 이 계열을 요구한다.
- **Python 3.14.3:** 버전이 정확히 맞아야 환경 점검을 통과한다.
- **Git for Windows와 Git LFS:** Git 설치 중 줄바꿈 옵션은 기본값(Checkout Windows-style)으로 둔다.

## 1. 받기 (Git Bash)

```bash
git lfs version
git clone https://github.com/HANJUSON/Large-Language-Models-and-ChatGPT.git
cd Large-Language-Models-and-ChatGPT
git lfs install --local
git config user.name "HANJUSON"
git config user.email "<기존 PC와 같은 주소>"
```

이메일 주소는 기존 PC의 저장소 폴더에서 `git config user.email`로 확인한다.

Git LFS 한도는 계정 전체 합산이다(저장 10 GiB, 내려받기 월 10 GiB). clone 한 번에 체크포인트 12개(5.6 GiB)를 받으므로 같은 달에 두 번 clone하지 않는다.

## 2. 제대로 받아졌는지 확인

```bash
git status --short --branch                 # "## main...origin/main" 한 줄만
git rev-parse --short 'freeze-1^{commit}'   # 0663dc2
git lfs ls-files | wc -l                    # 12
git lfs fsck                                # 오류 없음
```

`runs/*/checkpoint/` 아래 파일이 수백 MB가 아니라 몇백 바이트라면 내려받기 한도에 걸려 포인터 파일만 받은 것이다. 한도가 풀린 뒤(다음 달 1일) `git lfs pull`로 빠진 파일만 이어 받는다.

## 3. 가상환경

```bash
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 4. 기본 모델 캐시

세 모델의 토크나이저와 사전학습 가중치는 Hugging Face 캐시에서 고정 revision으로 불러온다. [학습 환경 및 초기 설정](SPEC.md#42-학습-환경-및-초기-설정)

- **권장:** 기존 PC의 `%USERPROFILE%\.cache\huggingface\hub` 폴더(약 1.2 GB)를 새 PC의 같은 위치에 복사한다. 기존 PC와 같은 파일이 보장된다.
- **복사하지 않을 때:** 아래처럼 인터넷으로 받는다(`HF_HUB_OFFLINE`을 붙이지 않는다). 5번의 오프라인 점검에서 파일이 없다고 나오면 복사 방법으로 바꾼다.

```bash
PYTHONUTF8=1 .venv/Scripts/python.exe scripts/check_env.py
PYTHONUTF8=1 .venv/Scripts/python.exe scripts/check_weights.py --download
```

## 5. 환경과 동결 상태 점검

```bash
PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe scripts/check_env.py
PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe scripts/check_weights.py
PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe scripts/check_tokenizers.py
PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe -m unittest discover -s tests
PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe scripts/make_freeze.py --stage 1 --check
```

- 앞의 세 점검은 통과해야 한다.
- 단위 테스트는 669개가 통과해야 한다(기존 PC에서 약 3분).
- 동결 1의 `spec` 항목은 당시 `README.md`의 해시를 가리킨다. 현재 커밋에서 아래처럼 `spec` 해시 차이 한 줄만 나오면 체크포인트 12개를 포함한 나머지 파일은 동결 기록과 일치한다. `README.md`에 커밋되지 않은 변경이 있으면 스크립트는 `F02`를 출력한다. [저장 위치와 동결 기록](SPEC.md#71-저장-위치와-동결-기록)

```
FAIL F09 --check: spec > sha256: freeze file 684475348a3c != fresh rebuild <README의 현재 해시>
```

## 6. Claude Code 준비

clone으로는 따라오지 않는 것이 두 가지 있다.

- **Claude Code 메모리:** 기존 PC의 `%USERPROFILE%\.claude\projects\<이 프로젝트 폴더>\memory\` 안의 파일. 작업 규칙이 들어 있다.
- **작업 메모:** 저장소 안의 `.omc/` 폴더(git에서 제외됨).

옮기는 순서:

1. 새 PC에 Claude Code와 OMC 플러그인을 설치한다. OMC는 설치 직후 플러그인 폴더에서 `npm ci && npm run build`를 해야 동작한다.
2. clone한 폴더에서 Claude Code를 한 번 실행한다. `%USERPROFILE%\.claude\projects\` 아래에 이 프로젝트용 폴더가 생긴다.
3. 기존 PC의 메모리 파일을 그 폴더의 `memory\`에 복사한다.

메모리를 복사하지 않으면 아래 글을 새 PC의 Claude Code에 첫 메시지로 붙여 넣는다.

```text
이 저장소는 다른 PC에서 진행하던 프로젝트를 clone한 것이다. 아래 상태와 규칙을 기억하고 따른다.

[상태]
- 먼저 README.md의 프로젝트 개요와 SPEC.md 9절을 읽는다. 세부 요구사항과 진행 기록은 SPEC.md에 있다.
- 기존 파일의 'README N절' 인용은 SPEC.md의 같은 절을 가리킨다.
- 4단계 완료. 동결 1 기록: freeze/freeze-1.json, 태그 freeze-1(커밋 0663dc2), 기록 대상 커밋 bb6d64b.
- 동결 1의 커밋과 태그는 2026-11-29에 GitHub에 올렸다. 5단계(최종 평가)는 시작 전이다.
- PC가 바뀌었다. 패키지 버전은 같지만 하드웨어가 다르므로, 5단계 예측 전에
  scripts/check_env.py를 통과시키고 PC 변경 사실을 SPEC.md에 기록할지 나에게 묻는다.

[규칙]
- 한국어로 답한다.
- datasets/의 test.csv 본문을 읽지 않는다. datasets/와 data/external/의 문장을 열어 보지 않는다.
  test와의 비교는 해시로만 한다. test 원문은 SPEC.md 3.2의 절차(5단계 추출)로만 쓴다.
- 동결 뒤에는 모델, 임계값, 증강, 평가 사례 규칙을 바꾸지 않는다. 바꿔야 하면 먼저 나에게 묻는다.
- README 수정은 항목 하나씩 바꿀 문구를 보고하고, 내가 "진행해"라고 한 뒤에만 고친다.
- 커밋은 내가 요청할 때만 한다. 커밋 요청은 커밋과 origin main 푸시를 함께 뜻한다.
- autopilot 실행 중에는 푸시가 막힌다. 우회하지 말고 나에게 맡긴다.
- 검수자는 사실대로 적는다. Claude 세션이 한 검수는 "사람 검수 아님"으로 적고
  HANJUSON 이름으로 기록하지 않는다.
- LLM이 쓴 레이블 데이터는 사람이 확인할 수 없으면 제안하지 않는다.
- git 커밋 이메일은 의도해서 정한 주소다. 바꾸지 않는다.
- 명령 형식(Git Bash, 저장소 루트):
  PYTHONUTF8=1 HF_HUB_OFFLINE=1 .venv/Scripts/python.exe <스크립트>
- scripts/make_freeze.py --stage 1 --check 는 최신 커밋에서 README(spec) 차이 한 줄로
  실패하는 것이 정상이다.
- Git LFS 한도: 저장 6.99 GiB / 10 GiB, 내려받기 월 10 GiB(계정 합산). 다시 clone하지 않는다.

[5단계 전에 내가 정할 것]
- ROB-04 결과의 지위(SPEC.md 9절에 보류로 적혀 있음)
- 최종 사례 검수자(HANJUSON 직접 또는 별도 Claude 세션)
- 제출 마감일(SPEC.md 8절 일정 칸, 동결 2 날짜)

[5단계에서 챙길 것]
- 스크립트를 새로 만든다: 최종 사례 추출·변형 생성, 외부 자료 변환, 동결 2 기록.
- 검수 전에 git diff --quiet bb6d64b -- data/cases/dev/REVIEW_GUIDE.md 로 검수 기준이
  바뀌지 않았는지 확인하고, 동결 2 기록에 이 파일의 해시를 넣는다.
- 동결 2 기록에 추출 후보 순서의 해시를 넣는다.
- 외부 자료 변환용 pyarrow는 학습 환경과 분리한 도구 환경에 버전을 고정해 설치한다.
- 예측 전에 환경 점검과 동결 해시 대조를 한다. 예측은 한 번만 실행한다.
```

## 알아 둘 점

상세 명세 4.2에는 "학습·평가 환경은 2단계 이후 바꾸지 않는다"고 적혀 있다. 패키지 버전은 `requirements.txt`로 같게 맞춰지지만 GPU와 드라이버는 달라질 수 있다. 5단계 예측을 새 PC에서 하면 사용자 확인 뒤 환경 변경을 `SPEC.md`의 진행 기록에 남긴다. [학습 환경 및 초기 설정](SPEC.md#42-학습-환경-및-초기-설정)
