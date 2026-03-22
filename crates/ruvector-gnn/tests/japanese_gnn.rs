//! GNN微分可能検索 + レイヤー + ReplayBufferの日本語テスト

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
fn test_gnn_differentiable_search_japanese() {
    use ruvector_gnn::search::{cosine_similarity, differentiable_search};

    let documents = vec![
        text_to_vec("Rustのメモリ安全性について", 64),
        text_to_vec("Pythonの機械学習ライブラリ", 64),
        text_to_vec("TypeScriptの型システム", 64),
        text_to_vec("Rustの並行処理とasync/await", 64),
        text_to_vec("JavaのSpring Bootフレームワーク", 64),
        text_to_vec("Rustのゼロコスト抽象化", 64),
    ];

    let query = text_to_vec("Rustのプログラミング", 64);
    let (indices, weights) = differentiable_search(&query, &documents, 3, 0.5);

    assert_eq!(indices.len(), 3);
    assert_eq!(weights.len(), 3);

    println!("\n=== GNN微分可能検索: 「Rustのプログラミング」 ===");
    for (idx, weight) in indices.iter().zip(weights.iter()) {
        let sim = cosine_similarity(&query, &documents[*idx]);
        println!("  index={} weight={:.4} cosine_sim={:.4}", idx, weight, sim);
    }

    assert!(weights.iter().all(|w| *w >= 0.0));
    let weight_sum: f32 = weights.iter().sum();
    assert!(weight_sum <= 1.0 + 1e-5);
}

#[test]
fn test_gnn_layer_forward_japanese() {
    use ruvector_gnn::layer::{LayerNorm, Linear};

    let input_dim = 64;
    let output_dim = 32;
    let linear = Linear::new(input_dim, output_dim);
    let norm = LayerNorm::new(output_dim, 1e-5);

    let texts = vec![
        "吾輩は猫である",
        "メロスは激怒した",
        "国境の長いトンネルを抜けると雪国であった",
    ];

    for text in texts {
        let input = text_to_vec(text, input_dim);
        let hidden = linear.forward(&input);
        assert_eq!(hidden.len(), output_dim);

        let normalized = norm.forward(&hidden);
        assert_eq!(normalized.len(), output_dim);

        let mean: f32 = normalized.iter().sum::<f32>() / output_dim as f32;
        let var: f32 =
            normalized.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / output_dim as f32;

        println!(
            "「{}」→ dim {} → norm: mean={:.4}, var={:.4}",
            text, output_dim, mean, var
        );
        assert!(mean.abs() < 0.2, "平均が大きすぎ: {}", mean);
        assert!((var - 1.0).abs() < 0.5, "分散が1から離れすぎ: {}", var);
    }
}

#[test]
fn test_gnn_replay_buffer_japanese() {
    use ruvector_gnn::replay::ReplayBuffer;

    let mut buffer = ReplayBuffer::new(100);

    let experiences = vec![
        "セマンティック検索でメモを見つける",
        "音声合成モデルの推論を高速化する",
        "エージェントの記憶ストリームを実装する",
        "HNSWインデックスのパラメータを調整する",
        "ベクトル量子化で圧縮率を上げる",
    ];

    for text in &experiences {
        let embedding = text_to_vec(text, 32);
        // add(query: &[f32], positive_ids: &[usize])
        buffer.add(&embedding, &[0, 1, 2]);
    }

    assert_eq!(buffer.len(), 5);

    let batch = buffer.sample(3);
    assert_eq!(batch.len(), 3);

    println!("ReplayBuffer: {} 件格納、3件サンプリング成功", buffer.len());

    let stats = buffer.distribution_stats();
    println!(
        "分布統計: mean={:?}, count={}",
        &stats.mean[..4.min(stats.mean.len())],
        stats.count
    );
}
