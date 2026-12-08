# תוצאות ריצות האימון

לכל ריצה יש אותו נתיב יחסי תחת `results` ותחת `checkpoints`. היומן `history.csv` מכיל את המדדים מכל האפוקים. הקובץ `best.pt` מכיל את המשקולות מהאפוק עם הדיוק המאוזן הגבוה ביותר בוולידציה.

## ולידציה מסוננת של 1,709 תמונות

בכל הריצות כאן שימש `seed=0`. `try1` מציין את הריצה השמורה הראשונה, ששמה הקודם היה ללא סיומת. `original` מציין את הטעינה המקורית, `fast` את הטעינה המהירה, ו־`deterministic` את הטעינה המהירה עם הגדרות `cuDNN` הדטרמיניסטיות.

### תלמיד עם 1,762 פרמטרים

| קצב למידה | ריצה | קוד האימון | שיא דיוק מאוזן | אפוק השיא / הסיום | קבצים |
|---|---|---|---:|---:|---|
| `0.0001` | `try1` | `fast` | 94.6797% | 189 / 200 | [יומן](student_baseline/val_1709/1762_params/lr_0.0001_seed_0_try1_fast/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.0001_seed_0_try1_fast/best.pt) |
| `0.0001` | `try2` | `deterministic` | 94.7228% | 189 / 200 | [יומן](student_baseline/val_1709/1762_params/lr_0.0001_seed_0_try2_deterministic/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.0001_seed_0_try2_deterministic/best.pt) |
| `0.0003` | `try1` | `original` | 95.7234% | 136 / 151 | [יומן](student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try1_original/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try1_original/best.pt) |
| `0.0003` | `try2` | `fast` | 94.5104% | 88 / 103 | [יומן](student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try2_fast/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try2_fast/best.pt) |
| `0.0003` | `try3` | `deterministic` | 94.5720% | 88 / 103 | [יומן](student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try3_deterministic/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.0003_seed_0_try3_deterministic/best.pt) |
| `0.001` | `try1` | `fast` | 94.6310% | 35 / 50 | [יומן](student_baseline/val_1709/1762_params/lr_0.001_seed_0_try1_fast/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.001_seed_0_try1_fast/best.pt) |
| `0.001` | `try2` · נבחר בכוונון | `deterministic` | 95.2074% | 58 / 73 | [יומן](student_baseline/val_1709/1762_params/lr_0.001_seed_0_try2_deterministic/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.001_seed_0_try2_deterministic/best.pt) |
| `0.001` | `try3` · חזרת שחזור | `deterministic` | 95.2074% | 58 / 73 | [יומן](student_baseline/val_1709/1762_params/lr_0.001_seed_0_try3_deterministic/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/1762_params/lr_0.001_seed_0_try3_deterministic/best.pt) |

### תלמיד עם 3,773 פרמטרים

שלוש ריצות הכוונון של התלמיד הזה השתמשו בקוד הטעינה המקורי.

| קצב למידה | שיא דיוק מאוזן | אפוק השיא / הסיום | קבצים |
|---|---:|---:|---|
| `0.0001` | 96.3175% | 174 / 189 | [יומן](student_baseline/val_1709/3773_params/lr_0.0001_seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/3773_params/lr_0.0001_seed_0/best.pt) |
| `0.0003` · נבחר בכוונון | 97.2948% | 88 / 103 | [יומן](student_baseline/val_1709/3773_params/lr_0.0003_seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/3773_params/lr_0.0003_seed_0/best.pt) |
| `0.001` | 97.1151% | 53 / 68 | [יומן](student_baseline/val_1709/3773_params/lr_0.001_seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1709/3773_params/lr_0.001_seed_0/best.pt) |

## ריצות פיתוח על הוולידציה המקורית של 1,712 תמונות

הריצות האלה נערכו לפני סינון שלוש הכפילויות בין סטי האימון והוולידציה.

| פרמטרים | seed | שיא דיוק מאוזן | אפוק השיא / הסיום | קבצים |
|---|---|---:|---:|---|
| 98,952 | ללא seed קבוע | 98.7069% | 52 / 67 | [יומן](student_baseline/val_1712/98952_params/seed_not_set/history.csv) · [משקולות](../checkpoints/student_baseline/val_1712/98952_params/seed_not_set/best.pt) |
| 25,168 | `0` | 98.1710% | 34 / 49 | [יומן](student_baseline/val_1712/25168_params/seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1712/25168_params/seed_0/best.pt) |
| 6,540 | `0` | 98.2199% | 80 / 95 | [יומן](student_baseline/val_1712/6540_params/seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1712/6540_params/seed_0/best.pt) |
| 3,773 | `0` | 97.1818% | 94 / 100 | [יומן](student_baseline/val_1712/3773_params/seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1712/3773_params/seed_0/best.pt) |
| 1,762 | `0` | 94.6664% | 85 / 100 | [יומן](student_baseline/val_1712/1762_params/seed_0/history.csv) · [משקולות](../checkpoints/student_baseline/val_1712/1762_params/seed_0/best.pt) |

## תוצאות המורה והנתונים

מדדי המורה זמינים בקובץ הייחוס ובתיקיית הוולידציה המסוננת. משקולות המורה מסודרות לפי seed. [קובץ הייחוס של המורה](teacher_reference.json) · [מדדי המורה בוולידציה המסוננת](filtered_validation/metrics.json) · [משקולות המורה](../checkpoints/teachers/) · [סיכום הנתונים](data_summary.json) · [גרפים](figures/)

נתיבי הפלט של ריצה חדשה נקבעים במשתנים `history_path` ו־`checkpoint_path` בסקריפט האימון. [סקריפט האימון](../src/train_studenLiora.py)
