def test_default_preview_dataset_seeded(test_client):
    stats_res = test_client.get("/api/clean/stats?dataset_id=preview-healthcare-cohort")
    assert stats_res.status_code == 200
    assert len(stats_res.json()["descriptive_statistics"]) >= 3

    pdf_res = test_client.get("/api/reports/pdf?dataset_id=preview-healthcare-cohort")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert len(pdf_res.content) > 1000


def test_api_root(test_client):
    res = test_client.get("/api/")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "online"
    assert "capabilities" in data
    assert len(data["capabilities"]) >= 5


def test_dataset_samples(test_client):
    for sample in ["healthcare", "financial", "ecommerce", "sensors", "timeseries", "computervision", "nlp", "audio"]:
        res = test_client.post(f"/api/datasets/sample/{sample}")
        assert res.status_code == 200, f"Sample {sample} failed: {res.text}"
        data = res.json()
        assert data["rows"] >= 10
        assert data["columns"] >= 3
        assert "data_quality_score" in data
        assert "completeness_score" in data
        assert "readiness_score" in data
        assert data["health_score"] >= 0


def test_data_cleaning_pipeline(test_client):
    sample_res = test_client.post("/api/datasets/sample/ecommerce")
    assert sample_res.status_code == 200
    sample_id = sample_res.json()["id"]

    clean_payload = {
        "dataset_id": sample_id,
        "options": {
            "missing_method": "median",
            "outlier_method": "iqr",
            "remove_duplicates": True,
            "scaling_method": "standard",
            "encoding_method": "onehot",
        }
    }
    res = test_client.post("/api/clean/", json=clean_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["cleaned_rows"] > 0
    assert len(data["pipeline_steps"]) >= 1
    assert data["dataset_id"] is not None
    assert data["updated_profile"]["id"] == data["dataset_id"]

    res2 = test_client.post("/api/clean/", json={**clean_payload, "dataset_id": data["dataset_id"]})
    assert res2.status_code == 200
    name2 = res2.json()["updated_profile"]["name"]
    assert not name2.startswith("Cleaned - Cleaned - ")


def test_statistical_suite(test_client):
    res = test_client.get("/api/clean/stats")
    assert res.status_code == 200
    data = res.json()
    assert "descriptive_statistics" in data
    assert "hypothesis_tests" in data
    assert len(data["descriptive_statistics"]) > 0


def test_universal_visualizations(test_client):
    res = test_client.get("/api/visualizations/all")
    assert res.status_code == 200
    data = res.json()
    assert "basic" in data
    assert "advanced" in data
    assert "business" in data
    assert "timeseries" in data
    assert "geospatial" in data
    assert data["total_catalog_count"] >= 50


def test_automl_pipeline(test_client):
    res = test_client.post("/api/automl/run", json={})
    assert res.status_code == 200
    data = res.json()
    assert "leaderboard" in data
    assert len(data["leaderboard"]) >= 3
    assert data["best_model"] is not None
    assert "evaluation_visuals" in data


def test_explainable_ai(test_client):
    res = test_client.get("/api/explainability/xai")
    assert res.status_code == 200
    data = res.json()
    assert "shap" in data
    assert "lime" in data
    assert "permutation_importance" in data


def test_tabular_deep_learning(test_client):
    res = test_client.get("/api/explainability/deep-learning?dataset_id=preview-healthcare-cohort")
    assert res.status_code == 200
    data = res.json()
    assert data["dataset_id"] == "preview-healthcare-cohort"
    assert data["framework"].startswith("PyTorch")
    assert data["problem_type"] in ("Classification", "Regression")
    assert len(data["architecture_comparison"]) == 3
    arch_names = {a["architecture"] for a in data["architecture_comparison"]}
    assert arch_names == {"TabularResNet", "TabularMLP", "TabularAutoencoder"}
    assert len(data["loss_curves"]) == 35
    assert len(data["feature_attributions"]) >= 1
    assert data["anomaly_detection"]["total_evaluated"] > 0
    assert len(data["anomaly_detection"]["error_curve"]) >= 5

    # Custom hyperparameter training on a regression dataset
    ts_prof = test_client.post("/api/datasets/sample/timeseries").json()
    train_res = test_client.post(
        "/api/explainability/deep-learning/train",
        json={
            "dataset_id": ts_prof["id"],
            "target_column": ts_prof["suggested_target"],
            "epochs": 20,
            "hidden_dim": 32,
            "learning_rate": 0.01,
            "dropout": 0.1,
        },
    )
    assert train_res.status_code == 200, f"Tabular DL train failed: {train_res.text}"
    trained = train_res.json()
    assert trained["dataset_id"] == ts_prof["id"]
    assert trained["problem_type"] == "Regression"
    assert len(trained["loss_curves"]) == 20
    assert trained["hyperparameters"]["hidden_dim"] == 32
    assert trained["loss_curves"][-1]["resnet_val_loss"] >= 0

    # Live What-If neural prediction across TabularResNet, TabularMLP, and Autoencoder
    pred_res = test_client.post(
        "/api/explainability/deep-learning/predict",
        json={"dataset_id": ts_prof["id"], "features": trained["default_sample"]},
    )
    assert pred_res.status_code == 200, f"Predict failed: {pred_res.text}"
    pred = pred_res.json()
    assert isinstance(pred["resnet_prediction"], (int, float))
    assert isinstance(pred["mlp_prediction"], (int, float))
    assert pred["autoencoder_recon_error"] >= 0
    assert isinstance(pred["is_anomaly"], bool)

    # Classification prediction on default healthcare dataset
    hc_pred = test_client.post(
        "/api/explainability/deep-learning/predict",
        json={"dataset_id": "preview-healthcare-cohort", "features": data["default_sample"]},
    )
    assert hc_pred.status_code == 200
    assert hc_pred.json()["resnet_confidence_pct"] is not None

    # Legacy Grad-CAM endpoint should be removed and missing dataset returns 404
    assert test_client.get("/api/reports/gradcam-pdf").status_code == 404
    assert test_client.get("/api/explainability/deep-learning?dataset_id=nonexistent-id").status_code == 404


def test_copilot_chat_and_insights(test_client):
    chat_res = test_client.post("/api/copilot/chat", json={"message": "What are the most important features?"})
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert len(chat_data["reply"]) > 20
    assert chat_data["sql_query"] is not None

    insights_res = test_client.get("/api/copilot/insights")
    assert insights_res.status_code == 200
    insights = insights_res.json()
    assert len(insights) >= 5


def test_executive_pdf_report(test_client):
    res = test_client.get("/api/reports/pdf")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF-")
    assert len(res.content) > 2500  # complete multi-section PDF bytes

    json_res = test_client.get("/api/reports/json")
    assert json_res.status_code == 200
    assert json_res.headers["content-type"].startswith("application/json")
    payload = json_res.json()
    expected_keys = [
        "1_dataset_profile",
        "2_column_schema",
        "3_data_preview",
        "4_descriptive_statistics",
        "5_hypothesis_tests_and_correlations",
        "6_visualizations_summary",
        "7_automl_results",
        "8_explainable_ai",
        "9_deep_learning_and_insights",
        "10_mlops_and_monitoring",
    ]
    for key in expected_keys:
        assert key in payload
    assert len(payload["2_column_schema"]) > 0
    assert len(payload["7_automl_results"]["leaderboard"]) >= 5
    dl_report = payload["9_deep_learning_and_insights"]["deep_learning"]
    assert len(dl_report["architecture_comparison"]) == 3
    assert "grad_cam" not in dl_report


def test_mlops_and_monitoring(test_client):
    deploy_res = test_client.get("/api/mlops/deployments")
    assert deploy_res.status_code == 200

    drift_res = test_client.get("/api/mlops/drift")
    assert drift_res.status_code == 200
    drift_data = drift_res.json()
    assert "data_drift_score" in drift_data
    assert "drift_details" in drift_data

    stream_res = test_client.get("/api/mlops/stream")
    assert stream_res.status_code == 200
    stream_data = stream_res.json()
    assert stream_data["records_per_second"] > 0

    created = test_client.post(
        "/api/mlops/deploy",
        json={"model_name": "XGBoost Classifier", "dataset_name": "Test Cohort", "feature_names": ["f1", "f2"]},
    )
    assert created.status_code == 200
    dep_id = created.json()["deployment_id"]
    initial_calls = created.json()["total_calls"]

    pred = test_client.post(f"/api/mlops/predict/{dep_id}", json={"features": {"f1": 10.5, "f2": 0.4}})
    assert pred.status_code == 200
    assert "prediction" in pred.json()

    after = test_client.get("/api/mlops/deployments").json()
    matched = [d for d in after if d["deployment_id"] == dep_id]
    assert matched and matched[0]["total_calls"] == initial_calls + 1


def test_headerless_data_and_scaled_visualizations(test_client):
    """Verify headerless .data upload (like iris.data), cleaning, AutoML, and zero-mean scaled visualizations."""
    rows = [
        "5.1,3.5,1.4,0.2,Iris-setosa",
        "4.9,3.0,1.4,0.2,Iris-setosa",
        "4.7,3.2,1.3,0.2,Iris-setosa",
        "5.0,3.6,1.4,0.2,Iris-setosa",
        "7.0,3.2,4.7,1.4,Iris-versicolor",
        "6.4,3.2,4.5,1.5,Iris-versicolor",
        "6.9,3.1,4.9,1.5,Iris-versicolor",
        "6.5,2.8,4.6,1.5,Iris-versicolor",
        "6.3,3.3,6.0,2.5,Iris-virginica",
        "5.8,2.7,5.1,1.9,Iris-virginica",
        "7.1,3.0,5.9,2.1,Iris-virginica",
        "6.5,3.0,5.8,2.2,Iris-virginica",
    ]
    upload = test_client.post(
        "/api/datasets/analyze",
        files={"file": ("iris.data", "\n".join(rows).encode("utf-8"), "text/plain")},
    )
    assert upload.status_code == 200
    profile = upload.json()
    assert profile["rows"] == 12
    col_names = [c["name"] for c in profile["column_profiles"]]
    assert "feature_1" in col_names
    assert "target_class" in col_names

    # Clean with Z-score scaling while auto-preserving categorical target_class
    clean = test_client.post(
        "/api/clean/",
        json={
            "dataset_id": profile["id"],
            "options": {
                "missing_method": "median",
                "outlier_method": "iqr",
                "remove_duplicates": False,
                "scaling_method": "standard",
                "encoding_method": "none",
            },
        },
    )
    assert clean.status_code == 200
    clean_id = clean.json()["dataset_id"]

    viz = test_client.get(f"/api/visualizations/all?dataset_id={clean_id}").json()
    assert viz["total_catalog_count"] >= 50
    rendered_total = sum(len(viz[cat]) for cat in ("basic", "advanced", "business", "timeseries", "geospatial"))
    assert rendered_total >= 50
    # Strip plot must represent multiple classes via evenly spaced sampling
    strip_cats = {pt["category"] for pt in viz["basic"]["strip_plot"]["data"]}
    assert len(strip_cats) == 3
    # Histogram bins must not collapse floats to repeated 0-0
    bins = [b["bin"] for b in viz["basic"]["histogram"]["data"]]
    assert len(set(bins)) >= 3
    # Sunburst must populate even with 1 categorical column
    assert len(viz["advanced"]["sunburst_chart"]["data"]) >= 3
    # Treemap & Pareto must remain strictly non-negative on Z-scored features
    assert all(item["size"] >= 0 for item in viz["advanced"]["treemap"]["data"])
    assert all(item["value"] >= 0 for item in viz["business"]["pareto_chart"]["data"])
    # Radar must show visible non-zero scores
    assert any(pt["score"] > 10 for pt in viz["advanced"]["radar_chart"]["data"])
    # Waterfall must avoid +-0 / all-zero flat bridge
    steps = viz["business"]["waterfall_chart"]["steps"]
    assert steps[0]["delta"] > 0
    assert str(steps[2]["delta"]) != "-0.0"

    # Multiclass AutoML must compute genuine Specificity & CV F1 Score
    ml_run = test_client.post("/api/automl/run", json={"dataset_id": clean_id}).json()
    assert ml_run["best_model"]
    top_metrics = ml_run["leaderboard"][0]["metrics"]
    assert "CV F1 Score" in top_metrics
    assert top_metrics["Specificity"] != 0.85  # not hardcoded fallback


def test_automl_per_dataset_cache(test_client):
    fin_id = test_client.post("/api/datasets/sample/financial").json()["id"]
    ecom_id = test_client.post("/api/datasets/sample/ecommerce").json()["id"]

    fin_run = test_client.get(f"/api/automl/latest?dataset_id={fin_id}").json()
    ecom_run = test_client.get(f"/api/automl/latest?dataset_id={ecom_id}").json()
    assert fin_run["dataset_id"] == fin_id
    assert ecom_run["dataset_id"] == ecom_id

    fin_again = test_client.get(f"/api/automl/latest?dataset_id={fin_id}").json()
    assert fin_again["id"] == fin_run["id"]
    assert fin_again["id"] != ecom_run["id"]


def test_automl_all_modalities_and_single_col_clustering(test_client):
    for sample_kind in ("timeseries", "computervision", "nlp"):
        prof = test_client.post(f"/api/datasets/sample/{sample_kind}").json()
        run = test_client.post(
            "/api/automl/run",
            json={"dataset_id": prof["id"], "problem_type": prof["detected_problem_type"]},
        )
        assert run.status_code == 200, f"{sample_kind} AutoML failed: {run.text}"
        assert len(run.json()["leaderboard"]) >= 6

    single_col = test_client.post(
        "/api/datasets/analyze",
        files={"file": ("single_col.csv", b"metric\n1.0\n2.2\n3.5\n4.1\n5.8\n6.0\n", "text/csv")},
    ).json()
    clus_run = test_client.post(
        "/api/automl/run",
        json={"dataset_id": single_col["id"], "problem_type": "Clustering"},
    )
    assert clus_run.status_code == 200, f"Single-col clustering failed: {clus_run.text}"
    assert len(clus_run.json()["leaderboard"]) >= 4


def test_r_dataset_and_2gb_chunked_upload(test_client, tmp_path):
    # 1. Text .r script with data.frame(...)
    r_script = (
        "customer_df <- data.frame(\n"
        "  age = c(24, 31, 45, 52, 38, 29),\n"
        "  spend = c(120.5, 340.0, 510.2, 620.8, 280.4, 195.0),\n"
        "  segment = c('Basic', 'Pro', 'Enterprise', 'Enterprise', 'Pro', 'Basic')\n"
        ")\n"
    )
    r_res = test_client.post(
        "/api/datasets/analyze",
        files={"file": ("customers.r", r_script.encode("utf-8"), "text/plain")},
    )
    assert r_res.status_code == 200, f".r dataset failed: {r_res.text}"
    r_prof = r_res.json()
    assert r_prof["file_type"] == "R Dataset"
    assert r_prof["rows"] == 6
    assert r_prof["columns"] == 3

    # 2. Binary .rds dataset via pyreadr
    import pandas as pd
    import pyreadr

    rds_path = tmp_path / "metrics.rds"
    pyreadr.write_rds(str(rds_path), pd.DataFrame({"x": [1.0, 2.5, 3.8, 4.1], "y": [10, 20, 30, 40]}))
    rds_res = test_client.post(
        "/api/datasets/analyze",
        files={"file": ("metrics.rds", rds_path.read_bytes(), "application/octet-stream")},
    )
    assert rds_res.status_code == 200, f".rds dataset failed: {rds_res.text}"
    assert rds_res.json()["file_type"] == "R Dataset"
    assert rds_res.json()["rows"] == 4

    # 3. 2 GB limit validation & chunked upload flow
    over_2gb = test_client.post(
        "/api/datasets/analyze/init",
        json={"filename": "huge.csv", "total_size": (2 * 1024 * 1024 * 1024) + 1024, "total_chunks": 129},
    )
    assert over_2gb.status_code == 413

    csv_bytes = b"col_a,col_b,label\n1,10,A\n2,20,B\n3,30,A\n4,40,B\n"
    init_res = test_client.post(
        "/api/datasets/analyze/init",
        json={"filename": "chunked_test.csv", "total_size": len(csv_bytes), "total_chunks": 2},
    )
    assert init_res.status_code == 200
    upload_id = init_res.json()["upload_id"]
    mid = len(csv_bytes) // 2
    c1 = test_client.post(
        "/api/datasets/analyze/chunk",
        data={"upload_id": upload_id, "chunk_index": "0"},
        files={"chunk": ("chunked_test.csv", csv_bytes[:mid], "application/octet-stream")},
    )
    assert c1.status_code == 200
    c2 = test_client.post(
        "/api/datasets/analyze/chunk",
        data={"upload_id": upload_id, "chunk_index": "1"},
        files={"chunk": ("chunked_test.csv", csv_bytes[mid:], "application/octet-stream")},
    )
    assert c2.status_code == 200
    done = test_client.post("/api/datasets/analyze/complete", json={"upload_id": upload_id})
    assert done.status_code == 200
    assert done.json()["rows"] == 4
    assert done.json()["columns"] == 3


def test_copilot_gemini_apify_test_key_and_sql(test_client, monkeypatch):
    import httpx

    # 1. SQL execution on active dataset (read-only SELECT allowed, DROP rejected)
    sql_ok = test_client.post(
        "/api/copilot/run-sql",
        json={"dataset_id": "preview-healthcare-cohort", "sql_query": "SELECT COUNT(*) AS total_rows FROM dataset;"},
    )
    assert sql_ok.status_code == 200, sql_ok.text
    assert sql_ok.json()["rows"][0]["total_rows"] > 0

    sql_bad = test_client.post(
        "/api/copilot/run-sql",
        json={"dataset_id": "preview-healthcare-cohort", "sql_query": "DROP TABLE dataset;"},
    )
    assert sql_bad.status_code == 400

    # 2. Mock Gemini test-key and chat with conversation history
    class _FakeGeminiResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"reply": "Gemini dataset summary ready.", "sql_query": "SELECT COUNT(*) AS n FROM dataset;", "code_snippet": "print(df.shape)"}'
                                }
                            ]
                        }
                    }
                ]
            }

    class _FakeGeminiModelsResp:
        status_code = 200

        def json(self):
            return {
                "models": [
                    {"name": "models/gemini-2.5-flash-preview-image", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                ]
            }

    async def _fake_gemini_get(self, url, **kwargs):
        assert "generativelanguage.googleapis.com/v1beta/models" in str(url)
        assert kwargs["params"]["key"] == "AIzaSyTestGeminiKey1234567890"
        return _FakeGeminiModelsResp()

    async def _fake_gemini_post(self, url, **kwargs):
        assert "generativelanguage.googleapis.com" in str(url)
        assert kwargs["params"]["key"] == "AIzaSyTestGeminiKey1234567890"
        return _FakeGeminiResp()

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_gemini_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_gemini_post)

    test_gem = test_client.post(
        "/api/copilot/test-key",
        json={"api_key": "AIzaSyTestGeminiKey1234567890", "api_provider": "auto"},
    )
    assert test_gem.status_code == 200
    assert test_gem.json()["valid"] is True
    assert test_gem.json()["provider"] == "gemini"
    assert test_gem.json()["model"] == "gemini-2.5-flash"
    assert "gemini-2.0-flash" in test_gem.json()["available_models"]
    assert "gemini-2.5-flash-preview-image" not in test_gem.json()["available_models"]
    assert "text-embedding-004" not in test_gem.json()["available_models"]

    chat_gem = test_client.post(
        "/api/copilot/chat",
        json={
            "message": "Summarize this dataset",
            "dataset_id": "preview-healthcare-cohort",
            "api_key": "AIzaSyTestGeminiKey1234567890",
            "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        },
    )
    assert chat_gem.status_code == 200
    assert chat_gem.json()["key_source"] == "manual"
    assert chat_gem.json()["provider_used"] == "gemini"
    assert "Gemini dataset summary" in chat_gem.json()["reply"]

    # 3. Mock Apify test-key and chat
    class _FakeApifyUserResp:
        status_code = 200

        def json(self):
            return {"data": {"username": "apify_tester"}}

    class _FakeApifyRunResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return [
                {
                    "text": '{"reply": "Apify actor response ready.", "sql_query": "SELECT * FROM dataset LIMIT 5;", "code_snippet": null}'
                }
            ]

    async def _fake_apify_get(self, url, **kwargs):
        assert "api.apify.com/v2/users/me" in str(url)
        assert kwargs["params"]["token"] == "apify_api_TestApifyToken12345"
        return _FakeApifyUserResp()

    async def _fake_apify_post(self, url, **kwargs):
        assert "api.apify.com/v2/acts/" in str(url)
        assert kwargs["params"]["token"] == "apify_api_TestApifyToken12345"
        return _FakeApifyRunResp()

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_apify_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_apify_post)

    test_apify = test_client.post(
        "/api/copilot/test-key",
        json={"api_key": "apify_api_TestApifyToken12345", "api_provider": "auto"},
    )
    assert test_apify.status_code == 200
    assert test_apify.json()["valid"] is True
    assert test_apify.json()["provider"] == "apify"
    assert "apify_tester" in test_apify.json()["message"]

    chat_apify = test_client.post(
        "/api/copilot/chat",
        json={
            "message": "Top 5 rows",
            "dataset_id": "preview-healthcare-cohort",
            "api_key": "apify_api_TestApifyToken12345",
        },
    )
    assert chat_apify.status_code == 200
    assert chat_apify.json()["key_source"] == "manual"
    assert chat_apify.json()["provider_used"] == "apify"
    assert "Apify actor response" in chat_apify.json()["reply"]

    # 4. Gemini 503 high-demand failover to next available model
    class _Fake503Resp:
        status_code = 503

        def raise_for_status(self):
            raise httpx.HTTPStatusError("503", request=None, response=self)

        def json(self):
            return {"error": {"message": "This model is currently experiencing high demand."}}

    call_urls = []

    async def _fake_failover_post(self, url, **kwargs):
        call_urls.append(str(url))
        if "gemini-2.5-flash:" in str(url):
            return _Fake503Resp()
        return _FakeGeminiResp()

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_gemini_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_failover_post)

    failover_test = test_client.post(
        "/api/copilot/test-key",
        json={"api_key": "AIzaSyTestGeminiKey1234567890", "api_provider": "gemini"},
    )
    assert failover_test.status_code == 200
    assert failover_test.json()["valid"] is True
    assert failover_test.json()["model"] == "gemini-2.0-flash"
    assert any("gemini-2.5-flash:" in u for u in call_urls)
    assert any("gemini-2.0-flash:" in u for u in call_urls)
