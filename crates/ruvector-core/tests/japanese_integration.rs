//! 日本語コンテンツによるRuVector統合テスト
//!
//! ユースケース:
//! - semantic-notes風: メモの意味検索
//! - memo-voice風: TTS用テキストの管理・検索
//! - generative_agents風: エージェント記憶のベクトル化・想起

use ruvector_core::types::{DbOptions, DistanceMetric, HnswConfig, SearchQuery};
use ruvector_core::{VectorDB, VectorEntry};
use std::collections::HashMap;
use tempfile::tempdir;

// ---------------------------------------------------------------------------
// ヘルパー: テキストから擬似embeddingを生成
// ---------------------------------------------------------------------------
fn text_to_pseudo_embedding(text: &str, dim: usize) -> Vec<f32> {
    let bytes: Vec<u8> = text.bytes().collect();
    (0..dim)
        .map(|i| {
            let b = bytes[i % bytes.len()] as f32;
            let seed = (i as f32 * 0.618034 + b * 0.01).sin();
            seed * 0.5 + 0.5
        })
        .collect()
}

#[test]
fn test_pseudo_embedding_deterministic() {
    let v1 = text_to_pseudo_embedding("東京タワー", 128);
    let v2 = text_to_pseudo_embedding("東京タワー", 128);
    assert_eq!(v1, v2);

    let v3 = text_to_pseudo_embedding("京都御所", 128);
    assert_ne!(v1, v3);
}

// ---------------------------------------------------------------------------
// シナリオ1: semantic-notes風 — 日本語メモの保存と検索
// ---------------------------------------------------------------------------
#[test]
fn test_japanese_memo_store_and_search() {
    let dir = tempdir().unwrap();
    let options = DbOptions {
        dimensions: 128,
        distance_metric: DistanceMetric::Cosine,
        storage_path: dir.path().join("memo.db").to_string_lossy().to_string(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 50,
            max_elements: 10_000,
        }),
        quantization: None,
    };
    let db = VectorDB::new(options).unwrap();

    let memos = vec![
        ("memo_1", "Rustのライフタイムについて学んだ。所有権とボローチェッカーが重要。"),
        ("memo_2", "Cloudflare Vectorizeでセマンティック検索を実装した。768次元のembeddingを使用。"),
        ("memo_3", "piper-plusで日本語TTSモデルを学習させた。ONNX形式でエクスポート済み。"),
        ("memo_4", "Generative Agentsの論文を読んだ。記憶ストリーム、リフレクション、計画が鍵。"),
        ("memo_5", "HNSWインデックスのパラメータチューニング。M=16, efConstruction=200が良さそう。"),
        ("memo_6", "Flow Matching TTSモデルの推論速度を改善。バッチサイズ32で最適化。"),
        ("memo_7", "WinUI 3でFluent Designのメモ帳アプリを作成中。AudioGraph APIで再生。"),
        ("memo_8", "SONAエンジンのEWC++でcatastrophic forgettingを防止。λ=2000が最適。"),
    ];

    let entries: Vec<VectorEntry> = memos
        .iter()
        .map(|(id, text)| {
            let mut metadata = HashMap::new();
            metadata.insert("text".to_string(), serde_json::json!(text));
            metadata.insert("lang".to_string(), serde_json::json!("ja"));
            VectorEntry {
                id: Some(id.to_string()),
                vector: text_to_pseudo_embedding(text, 128),
                metadata: Some(metadata),
            }
        })
        .collect();

    let ids = db.insert_batch(entries).unwrap();
    assert_eq!(ids.len(), 8);

    let query_text = "テキスト音声合成モデルの学習";
    let results = db
        .search(SearchQuery {
            vector: text_to_pseudo_embedding(query_text, 128),
            k: 3,
            filter: None,
            ef_search: Some(100),
        })
        .unwrap();

    assert_eq!(results.len(), 3);
    for result in &results {
        let meta = result.metadata.as_ref().unwrap();
        let text = meta.get("text").unwrap().as_str().unwrap();
        assert!(!text.is_empty());
        assert_eq!(meta.get("lang").unwrap().as_str().unwrap(), "ja");
        println!("  score={:.4} id={} text={}", result.score, result.id, text);
    }
}

// ---------------------------------------------------------------------------
// シナリオ2: generative_agents風 — エージェント記憶ストリーム
// ---------------------------------------------------------------------------
#[test]
fn test_agent_memory_stream() {
    let dir = tempdir().unwrap();
    let options = DbOptions {
        dimensions: 256,
        distance_metric: DistanceMetric::Cosine,
        storage_path: dir.path().join("memory.db").to_string_lossy().to_string(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 50,
            max_elements: 10_000,
        }),
        quantization: None,
    };
    let db = VectorDB::new(options).unwrap();

    let memories: Vec<(&str, &str, &str, i32, i32)> = vec![
        ("mem_001", "observation", "田中は朝7時に起きてコーヒーを淹れた", 1, 5),
        ("mem_002", "observation", "田中は通勤電車で技術書を読んでいる", 2, 3),
        ("mem_003", "observation", "田中は昼休みに同僚の佐藤と食堂でラーメンを食べた", 3, 4),
        ("mem_004", "reflection", "田中は毎朝コーヒーを飲む習慣があることに気づいた", 4, 7),
        ("mem_005", "plan", "田中は今週末にRustの勉強会に参加する予定だ", 5, 6),
        ("mem_006", "observation", "田中は夕方のミーティングでプロジェクトの進捗を報告した", 6, 4),
        ("mem_007", "reflection", "田中は佐藤との昼食が日課になっていると感じた", 7, 8),
        ("mem_008", "observation", "田中は帰宅後にRuVectorのコードを書いている", 8, 5),
        ("mem_009", "plan", "田中は来月のカンファレンスでベクトルDBについて発表する", 9, 9),
        ("mem_010", "observation", "田中は深夜2時まで論文を読んでいた", 10, 3),
    ];

    let entries: Vec<VectorEntry> = memories
        .iter()
        .map(|(id, mem_type, description, timestamp, importance)| {
            let mut metadata = HashMap::new();
            metadata.insert("type".to_string(), serde_json::json!(mem_type));
            metadata.insert("description".to_string(), serde_json::json!(description));
            metadata.insert("timestamp".to_string(), serde_json::json!(timestamp));
            metadata.insert("importance".to_string(), serde_json::json!(importance));
            metadata.insert("agent".to_string(), serde_json::json!("田中"));

            VectorEntry {
                id: Some(id.to_string()),
                vector: text_to_pseudo_embedding(description, 256),
                metadata: Some(metadata),
            }
        })
        .collect();

    let ids = db.insert_batch(entries).unwrap();
    assert_eq!(ids.len(), 10);

    // 想起テスト
    let query = "食事や食べ物について";
    let results = db
        .search(SearchQuery {
            vector: text_to_pseudo_embedding(query, 256),
            k: 3,
            filter: None,
            ef_search: Some(100),
        })
        .unwrap();

    assert_eq!(results.len(), 3);
    println!("\n=== 食事に関する記憶の想起 ===");
    for r in &results {
        let meta = r.metadata.as_ref().unwrap();
        println!(
            "  [{:.4}] ({}) {}",
            r.score,
            meta["type"].as_str().unwrap(),
            meta["description"].as_str().unwrap()
        );
    }

    let query2 = "プログラミングやコードを書くこと";
    let results2 = db
        .search(SearchQuery {
            vector: text_to_pseudo_embedding(query2, 256),
            k: 3,
            filter: None,
            ef_search: Some(100),
        })
        .unwrap();

    assert_eq!(results2.len(), 3);
    println!("\n=== プログラミングに関する記憶の想起 ===");
    for r in &results2 {
        let meta = r.metadata.as_ref().unwrap();
        println!(
            "  [{:.4}] ({}) {}",
            r.score,
            meta["type"].as_str().unwrap(),
            meta["description"].as_str().unwrap()
        );
    }
}

// ---------------------------------------------------------------------------
// シナリオ3: memo-voice風 — TTS用テキストチャンク管理
// ---------------------------------------------------------------------------
#[test]
fn test_tts_text_chunk_management() {
    let dir = tempdir().unwrap();
    let options = DbOptions {
        dimensions: 128,
        distance_metric: DistanceMetric::Euclidean,
        storage_path: dir.path().join("tts.db").to_string_lossy().to_string(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 50,
            max_elements: 10_000,
        }),
        quantization: None,
    };
    let db = VectorDB::new(options).unwrap();

    let chunks = vec![
        ("chunk_01", "吾輩は猫である。名前はまだ無い。", "natsume_soseki", 22050),
        ("chunk_02", "どこで生れたかとんと見当がつかぬ。", "natsume_soseki", 22050),
        ("chunk_03", "祇園精舎の鐘の声、諸行無常の響きあり。", "heike_monogatari", 22050),
        ("chunk_04", "沙羅双樹の花の色、盛者必衰のことわりをあらはす。", "heike_monogatari", 22050),
        ("chunk_05", "国境の長いトンネルを抜けると雪国であった。", "kawabata_yasunari", 22050),
        ("chunk_06", "夜の底が白くなった。", "kawabata_yasunari", 22050),
        ("chunk_07", "メロスは激怒した。", "dazai_osamu", 22050),
        ("chunk_08", "必ず、かの邪智暴虐の王を除かなければならぬと決意した。", "dazai_osamu", 22050),
    ];

    let entries: Vec<VectorEntry> = chunks
        .iter()
        .map(|(id, text, source, sample_rate)| {
            let mut metadata = HashMap::new();
            metadata.insert("text".to_string(), serde_json::json!(text));
            metadata.insert("source".to_string(), serde_json::json!(source));
            metadata.insert("sample_rate".to_string(), serde_json::json!(sample_rate));
            metadata.insert(
                "char_count".to_string(),
                serde_json::json!(text.chars().count()),
            );

            VectorEntry {
                id: Some(id.to_string()),
                vector: text_to_pseudo_embedding(text, 128),
                metadata: Some(metadata),
            }
        })
        .collect();

    let ids = db.insert_batch(entries).unwrap();
    assert_eq!(ids.len(), 8);

    let query_text = "猫が主人公の話";
    let results = db
        .search(SearchQuery {
            vector: text_to_pseudo_embedding(query_text, 128),
            k: 4,
            filter: None,
            ef_search: Some(100),
        })
        .unwrap();

    assert_eq!(results.len(), 4);
    println!("\n=== TTS チャンク検索結果 ===");
    for r in &results {
        let meta = r.metadata.as_ref().unwrap();
        println!(
            "  [{:.4}] [{}] {}",
            r.score,
            meta["source"].as_str().unwrap(),
            meta["text"].as_str().unwrap()
        );
        // char_countが正しく保存されていることを確認
        let text = meta["text"].as_str().unwrap();
        let stored_count = meta["char_count"].as_u64().unwrap() as usize;
        assert_eq!(text.chars().count(), stored_count);
    }
}

// ---------------------------------------------------------------------------
// シナリオ4: 日本語メタデータのUnicode正確性テスト
// ---------------------------------------------------------------------------
#[test]
fn test_unicode_metadata_roundtrip() {
    let dir = tempdir().unwrap();
    let options = DbOptions {
        dimensions: 64,
        distance_metric: DistanceMetric::Cosine,
        storage_path: dir.path().join("unicode.db").to_string_lossy().to_string(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 50,
            max_elements: 1000,
        }),
        quantization: None,
    };
    let db = VectorDB::new(options).unwrap();

    let test_cases = vec![
        ("ひらがな", "あいうえおかきくけこ"),
        ("カタカナ", "アイウエオカキクケコ"),
        ("漢字", "東京都港区六本木"),
        ("絵文字", "\u{1f1ef}\u{1f1f5}\u{1f5fc}\u{1f363}\u{1f38e}\u{1f338}"),
        ("混合", "Claude Code（クロード・コード）は便利です"),
        ("半角カナ", "\u{ff8a}\u{ff9d}\u{ff76}\u{ff78}\u{ff76}\u{ff80}\u{ff76}\u{ff85}"),
        ("旧字体", "學問藝術國語辭典"),
        ("記号", "〒100-0001 ☎03-1234-5678"),
    ];

    let entries: Vec<VectorEntry> = test_cases
        .iter()
        .enumerate()
        .map(|(i, (label, text))| {
            let mut metadata = HashMap::new();
            metadata.insert("label".to_string(), serde_json::json!(label));
            metadata.insert("text".to_string(), serde_json::json!(text));

            VectorEntry {
                id: Some(format!("unicode_{}", i)),
                vector: text_to_pseudo_embedding(text, 64),
                metadata: Some(metadata),
            }
        })
        .collect();

    let ids = db.insert_batch(entries).unwrap();
    assert_eq!(ids.len(), 8);

    // 全メタデータが正しくラウンドトリップすることを確認
    for (i, (_label, original_text)) in test_cases.iter().enumerate() {
        let results = db
            .search(SearchQuery {
                vector: text_to_pseudo_embedding(original_text, 64),
                k: 1,
                filter: None,
                ef_search: Some(100),
            })
            .unwrap();

        assert!(!results.is_empty(), "検索結果が空: {}", original_text);
        let meta = results[0].metadata.as_ref().unwrap();
        let retrieved_text = meta["text"].as_str().unwrap();

        assert_eq!(
            results[0].id,
            format!("unicode_{}", i),
            "ID不一致: {} → 取得ID={}",
            original_text,
            results[0].id
        );
        assert_eq!(
            retrieved_text, *original_text,
            "テキスト不一致: 期待={}, 取得={}",
            original_text, retrieved_text
        );
    }
    println!(
        "Unicode roundtrip: 全{}件のテストケースが正常に通過",
        test_cases.len()
    );
}

// ---------------------------------------------------------------------------
// シナリオ5: 大量日本語データのバッチ挿入・検索パフォーマンス
// ---------------------------------------------------------------------------
#[test]
fn test_japanese_batch_performance() {
    let dir = tempdir().unwrap();
    let options = DbOptions {
        dimensions: 128,
        distance_metric: DistanceMetric::Cosine,
        storage_path: dir.path().join("perf.db").to_string_lossy().to_string(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 50,
            max_elements: 10_000,
        }),
        quantization: None,
    };
    let db = VectorDB::new(options).unwrap();

    let entries: Vec<VectorEntry> = (0..1000)
        .map(|i| {
            let text = format!(
                "メモ番号{}。これはテスト用の日本語テキストです。カテゴリ: {}。",
                i,
                match i % 5 {
                    0 => "技術",
                    1 => "日記",
                    2 => "読書",
                    3 => "アイデア",
                    _ => "雑記",
                }
            );
            let mut metadata = HashMap::new();
            metadata.insert("text".to_string(), serde_json::json!(&text));
            metadata.insert("category".to_string(), serde_json::json!(i % 5));

            VectorEntry {
                id: Some(format!("batch_{:04}", i)),
                vector: text_to_pseudo_embedding(&text, 128),
                metadata: Some(metadata),
            }
        })
        .collect();

    let start = std::time::Instant::now();
    let ids = db.insert_batch(entries).unwrap();
    let insert_elapsed = start.elapsed();
    assert_eq!(ids.len(), 1000);
    println!(
        "1000件の日本語メモ挿入: {:?} ({:.0} entries/sec)",
        insert_elapsed,
        1000.0 / insert_elapsed.as_secs_f64()
    );

    let start = std::time::Instant::now();
    for i in 0..100 {
        let query_text = format!("テスト検索クエリ番号{}", i);
        let results = db
            .search(SearchQuery {
                vector: text_to_pseudo_embedding(&query_text, 128),
                k: 10,
                filter: None,
                ef_search: Some(50),
            })
            .unwrap();
        assert_eq!(results.len(), 10);
    }
    let search_elapsed = start.elapsed();
    println!(
        "100回の検索: {:?} ({:.0} queries/sec)",
        search_elapsed,
        100.0 / search_elapsed.as_secs_f64()
    );
}
