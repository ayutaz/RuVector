//! SONA学習ループの日本語テスト

fn text_to_vec(text: &str, dim: usize) -> Vec<f32> {
    let bytes: Vec<u8> = text.bytes().collect();
    (0..dim)
        .map(|i| {
            let b = bytes[i % bytes.len()] as f32;
            (i as f32 * 0.618034 + b * 0.01).sin() * 0.5 + 0.5
        })
        .collect()
}

#[test]
fn test_sona_japanese_learning_loop() {
    use ruvector_sona::{SonaConfig, SonaEngine};

    let engine = SonaEngine::with_config(SonaConfig {
        hidden_dim: 128,
        embedding_dim: 128,
        ..Default::default()
    });

    let queries = vec![
        ("Rustの所有権について教えて", 0.9_f32),
        ("ベクトルデータベースの比較", 0.7),
        ("東京の天気", 0.3),
        ("HNSWインデックスのチューニング", 0.95),
        ("日本語TTSモデルの学習方法", 0.85),
        ("Generative Agentsのメモリストリーム", 0.8),
        ("Cloudflare Vectorizeの設定方法", 0.6),
        ("SONAエンジンのEWC++パラメータ", 0.92),
    ];

    for (text, quality) in &queries {
        let embedding = text_to_vec(text, 128);
        let mut builder = engine.begin_trajectory(embedding);
        builder.add_step(
            text_to_vec(&format!("結果: {}", text), 128),
            vec![],
            *quality,
        );
        engine.end_trajectory(builder, *quality);
    }

    let result = engine.force_learn();
    println!("SONA学習結果: {}", result);
    assert!(result.contains("trajectories"));

    // MicroLoRA適用
    let input = text_to_vec("テストクエリ", 128);
    let mut output = vec![0.0f32; 128];
    engine.apply_micro_lora(&input, &mut output);

    println!(
        "MicroLoRA出力: max={:.8}, min={:.8}",
        output.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        output.iter().cloned().fold(f32::INFINITY, f32::min)
    );

    let stats = engine.stats();
    println!("SONA統計: {:?}", stats);
}

#[test]
fn test_sona_ewc_multi_task_forgetting() {
    use ruvector_sona::{EwcConfig, EwcPlusPlus};

    let config = EwcConfig {
        param_count: 64,
        max_tasks: 5,
        initial_lambda: 2000.0,
        ..Default::default()
    };
    let mut ewc = EwcPlusPlus::new(config);

    // タスクA: TTS関連
    let weights_a: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
    let gradients_a: Vec<f32> = (0..64).map(|i| (i as f32 * 0.05).cos() * 0.01).collect();

    for _ in 0..50 {
        ewc.update_fisher(&gradients_a);
    }
    ewc.set_optimal_weights(&weights_a);
    ewc.start_new_task(); // タスクAを登録

    // タスクB: 検索関連
    let weights_b: Vec<f32> = (0..64).map(|i| (i as f32 * 0.2).cos()).collect();
    let gradients_b: Vec<f32> = (0..64).map(|i| (i as f32 * 0.03).sin() * 0.01).collect();

    for _ in 0..50 {
        ewc.update_fisher(&gradients_b);
    }

    // regularization_loss: タスクAの最適重みから離れるほどペナルティ大
    let penalty_same = ewc.regularization_loss(&weights_a);
    let penalty_diff = ewc.regularization_loss(&weights_b);

    println!("EWC penalty (same): {:.6}", penalty_same);
    println!("EWC penalty (diff): {:.6}", penalty_diff);

    assert!(
        penalty_same <= penalty_diff,
        "same={:.6} > diff={:.6}",
        penalty_same,
        penalty_diff
    );
}
