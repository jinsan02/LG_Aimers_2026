# LG Aimers 8기 · EXAONE 경량화

EXAONE 1.2B의 가중치 정밀도와 문맥 길이를 바꿔 제한된 GPU에서 비교했습니다.

## 1. 팀 소개

2인 팀

| [노진산](https://github.com/jinsan02) |
|---|
| 양자화 방식·캘리브레이션 데이터 비교, 제출 패키징 |

## 2. 프로젝트 개요

메모리에 들어가는 모델도 평가 시간과 정확도 조건을 함께 만족해야 합니다.  
양자화 방식에 따라 캘리브레이션 데이터 선택이 영향을 줍니다.  
평가 서버에 제출한 버전과 내부 후속 버전을 나눠 기록했습니다.

**목표** 제출 가능한 조합을 찾고 최고 점수를 낸 설정을 재확인합니다.

## 3. 기술 스택

![Python](https://img.shields.io/badge/Python-34465A?style=flat-square) ![vLLM](https://img.shields.io/badge/vLLM-34465A?style=flat-square) ![FP8](https://img.shields.io/badge/FP8-34465A?style=flat-square) ![AWQ](https://img.shields.io/badge/AWQ-34465A?style=flat-square)

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 제출용 빌드 | [01_workspace/final.py](https://github.com/jinsan02/LG_Aimers_2026/blob/419b167ec95bdcd7272a97182740c74252ec62bc/01_workspace/final.py) |
| 벤치마크 | [01_workspace/benchmark.py](https://github.com/jinsan02/LG_Aimers_2026/blob/419b167ec95bdcd7272a97182740c74252ec62bc/01_workspace/benchmark.py) |
| 후속 AWQ 실험 | [01_workspace/train_v50.py](https://github.com/jinsan02/LG_Aimers_2026/blob/419b167ec95bdcd7272a97182740c74252ec62bc/01_workspace/train_v50.py) |

## 5. 요구사항 명세

최고 점수를 얻은 v37과 최종 내부 실험 v58의 설정을 구분합니다.

[저장소 이슈 목록](https://github.com/jinsan02/LG_Aimers_2026/issues) · [구현 근거](https://github.com/jinsan02/LG_Aimers_2026/blob/419b167ec95bdcd7272a97182740c74252ec62bc/01_workspace/train_v50.py)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["캘리브레이션 표본"] --> N1["양자화 설정"] --> N2["패키지 버전"] --> N3["제출 기록"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/LG_Aimers_2026/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

![시스템 구성](https://raw.githubusercontent.com/jinsan02/LG_Aimers_2026/419b167ec95bdcd7272a97182740c74252ec62bc/docs/img/two_versions.svg)

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/LG_Aimers_2026/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

팀 최종 115위/628팀. v37 FP8 제출은 Public 0.6153749319, 평가 시간 9분 45초였습니다. v58은 내부 후속 버전입니다.

![제출 기록에서 확인할 수 있는 점수 변화입니다.](https://raw.githubusercontent.com/jinsan02/LG_Aimers_2026/419b167ec95bdcd7272a97182740c74252ec62bc/docs/img/scores.svg)

제출 기록에서 확인할 수 있는 점수 변화입니다.

[기존 상세 문서](https://github.com/jinsan02/LG_Aimers_2026/blob/419b167ec95bdcd7272a97182740c74252ec62bc/readme.md)

## 9. 회고

후속 버전에서 문맥 길이를 늘리고 양자화 방식도 바꿨지만, 서버에서 가장 높은 점수를 받은 제출은 앞서 만든 FP8 버전이었습니다.  
나중에 어떤 설정을 다시 써야 할지 알 수 있도록 최고 점수 제출본과 마지막 개발본을 구분하고, 캘리브레이션 표본과 빌드 스크립트를 각각의 버전에 연결했습니다.
