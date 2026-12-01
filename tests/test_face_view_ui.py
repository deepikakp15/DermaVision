from html.parser import HTMLParser
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ElementLocationParser(HTMLParser):
    VOID_ELEMENTS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.elements_by_id = {}

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        element = (tag, set((attrs.get("class") or "").split()), attrs.get("id"))
        ancestors = self.stack + [element]
        element_id = attrs.get("id")
        if element_id:
            self.elements_by_id.setdefault(element_id, []).append(ancestors)
        if tag not in self.VOID_ELEMENTS:
            self.stack.append(element)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break


class FaceViewUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
        cls.script = (PROJECT_ROOT / "script.js").read_text(encoding="utf-8")
        cls.workspace_css = (
            PROJECT_ROOT / "analysis-workspace.css"
        ).read_text(encoding="utf-8")
        cls.dom = ElementLocationParser()
        cls.dom.feed(cls.html)

    def test_clinic_search_uses_the_dashboard_panel_and_real_location_fallback(self):
        for element_id in ("clinic-search-open", "clinic-search-panel"):
            locations = self.dom.elements_by_id.get(element_id, [])
            with self.subTest(element_id=element_id):
                self.assertEqual(len(locations), 1)
        panel = self.dom.elements_by_id["clinic-search-panel"][0]
        ancestor_ids = {element_id for _, _, element_id in panel}
        self.assertIn("dashboard-clinics", ancestor_ids)
        self.assertIn('id="clinic-location-refresh"', self.html)
        self.assertIn('id="clinic-locality-form"', self.html)
        form_position = self.html.index('id="clinic-locality-form"')
        form_start = self.html.rfind("<form", 0, form_position)
        form_end = self.html.index(">", form_position)
        self.assertIn("hidden", self.html[form_start:form_end])
        self.assertIn("OpenStreetMap", self.html)
        self.assertNotIn("clinic-maps-fallback", self.html)

    def test_reconstruction_api_response_is_loaded_as_a_textured_glb_before_view_is_shown(self):
        flow_start = self.script.index("async function createFaceView()")
        flow_end = self.script.index('faceButton?.addEventListener("click"', flow_start)
        flow = self.script[flow_start:flow_end]
        self.assertIn('requestFaceApi("/api/reconstruct-face"', flow)
        self.assertIn("await showFaceEstimate(", flow)
        self.assertIn('style.display = "block"', flow)
        self.assertIn("Retry face view", flow)
        self.assertIn("Face visualization failed:", flow)

        loader_start = self.script.index("async function showFaceEstimate")
        loader_end = self.script.index("function applyFaceDisplayOptions", loader_start)
        loader = self.script[loader_start:loader_end]
        self.assertIn("loader.parse(binary", loader)
        self.assertIn("faceViewer.scene.add(faceGroup)", loader)
        self.assertIn("faceViewer.model = faceGroup", loader)
        self.assertIn("The baked face texture could not be decoded.", loader)

    def test_face_view_upload_analyzes_selected_file_without_saving_a_copy(self):
        start = self.script.index("async function handleFile(")
        end = self.script.index("function removeImage()", start)
        flow = self.script[start:end]
        self.assertIn("void runAnalysis(file, selectionId)", flow)
        self.assertIn("void createFaceView()", flow)
        self.assertNotIn("storePhoto", self.script)
        self.assertNotIn("Saving your portrait", flow)
        self.assertNotIn("requestTrainingConsent", self.script)
        self.assertNotIn("photo-training-consent", self.html)
        analysis_start = self.script.index("async function runAnalysis(")
        analysis_end = self.script.index("function escapeHtml", analysis_start)
        analysis_flow = self.script[analysis_start:analysis_end]
        self.assertIn('requestFaceApi("/api/analyze"', analysis_flow)
        self.assertNotIn("photoApiRequest", analysis_flow)
        self.assertIn("activeAnalysisRunId !== null", self.script)
        self.assertIn("activeFaceReconstructionRunId !== null", self.script)

    def test_results_navigation_waits_for_analysis_and_reconstruction(self):
        self.assertIn('id = "analysis-results-navigation"', self.script)
        self.assertIn("analysisSucceeded &&", self.script)
        self.assertIn("reconstructionSucceeded;", self.script)
        self.assertIn("navigation.hidden = !ready", self.script)
        self.assertIn("faceSections.hidden = true", self.script)
        self.assertIn('data-results-view="nutrition"', self.script)
        self.assertIn('data-results-view="treatment"', self.script)

    def test_analysis_failure_displays_the_actual_api_error(self):
        start = self.script.index("async function runAnalysis(")
        end = self.script.index("function escapeHtml", start)
        flow = self.script[start:end]
        self.assertIn("error.message.trim()", flow)
        self.assertIn(
            "const failureMessage = `Image analysis could not be completed: ${failureReason}`",
            flow,
        )
        self.assertIn("showUploadError(failureMessage)", flow)

    def test_analyze_is_not_a_navigation_page_and_storage_consent_is_not_required(self):
        self.assertNotIn('data-page-link="analyze"', self.html)
        self.assertNotIn('href="#page-analyze"', self.html)
        self.assertNotIn("page-analyze", self.script)
        self.assertNotIn('id="analyze-btn"', self.html)
        self.assertNotIn("analyze-workflow", self.html)
        self.assertNotIn('data-face-view="front"', self.html)
        self.assertNotIn('id="face-upload-grid"', self.html)
        self.assertNotIn("Capture portrait with camera", self.html)
        self.assertEqual(self.html.count('type="file"'), 1)
        self.assertNotIn("storageConsentId", self.script)
        self.assertNotIn("photo-storage-consent", self.dom.elements_by_id)
        self.assertNotIn("photo-training-consent", self.dom.elements_by_id)
        self.assertIn('accept="image/jpeg,image/png,image/webp"', self.html)
        self.assertIn("const MAX_FILE_BYTES = 15 * 1024 * 1024", self.script)

    def test_new_photo_flow_has_no_storage_or_training_consent_controls(self):
        self.assertNotIn("photo-training-consent", self.dom.elements_by_id)
        self.assertNotIn("Optional, separate model-development opt-in for this photo", self.html)
        self.assertNotIn('type="checkbox"', self.html)
        self.assertIn("function handleFileFromPicker(input)", self.script)
        self.assertIn("input.value = \"\";", self.script)
        self.assertNotIn("photo-storage-status", self.dom.elements_by_id)
        self.assertNotIn("face-photo-storage-status", self.dom.elements_by_id)
        self.assertIn("Previously saved photos", self.html)
        self.assertIn("New portraits are analyzed without being saved.", self.html)
        self.assertNotIn(
            'document.querySelector(\'[aria-labelledby="saved-photos-heading"]\')?.remove()',
            self.script,
        )

    def test_face_view_upload_workspace_keeps_its_height_in_the_flex_layout(self):
        self.assertIn(
            "#page-face-view #face-upload-workspace",
            self.workspace_css,
        )
        self.assertIn("flex: 0 0 auto;", self.workspace_css)

    def test_workspace_has_all_real_result_sections_and_a_partial_face_state(self):
        for section in ("overview", "scores", "appearance", "acne", "guidance", "clinics"):
            with self.subTest(section=section):
                self.assertIn(f'data-analysis-tab="{section}"', self.script)
                self.assertIn(f'data-analysis-panel="{section}"', self.script)
        self.assertIn('id="immersive-face-state"', self.script)
        self.assertIn('id="immersive-face-retry"', self.script)
        self.assertIn("allowPending = false", self.script)

    def test_feature_overlays_use_experimental_maps_and_switch_in_place(self):
        self.assertIn(
            'response.analysis_type !== "experimental_image_evidence_candidates"',
            self.script,
        )
        self.assertIn("response.source_coordinate_space !==", self.script)
        self.assertIn('"EXIF-oriented uploaded image pixels"', self.script)
        self.assertIn('texture.flipY = false;', self.script)
        self.assertIn("overlay.material.opacity = featureOverlayOpacity", self.script)
        self.assertIn("featureState.visible = showSelected && featureName === name", self.script)
        self.assertIn("Could not load the ${name} visual overlay.", self.script)

        selection_start = self.script.index(
            'document.querySelectorAll("[data-feature-attention]").forEach'
        )
        selection_end = self.script.index("function restoreFaceCamera", selection_start)
        selection_handler = self.script[selection_start:selection_end]
        self.assertNotIn("createFaceView(", selection_handler)
        self.assertNotIn("showFaceEstimate(", selection_handler)

    def test_location_request_uses_fresh_browser_coordinates_and_searches_the_provider(self):
        start = self.script.index("function requestClinicDeviceLocation()")
        end = self.script.index("function openClinicSearch()", start)
        location_flow = self.script[start:end]
        self.assertIn("navigator.geolocation.getCurrentPosition(", location_flow)
        self.assertIn("maximumAge: 0", location_flow)
        self.assertIn("timeout: 12000", location_flow)
        self.assertIn("Number.isFinite(latitude)", location_flow)
        self.assertIn("Number.isFinite(longitude)", location_flow)
        self.assertIn("Location access was denied.", location_flow)
        self.assertIn("Try again or search by area below", location_flow)
        self.assertIn("/api/clinics/search", self.script)
        self.assertIn("navigator.permissions.query", self.script)

    def test_clinic_results_are_rendered_from_provider_data_without_search_redirects(self):
        self.assertIn('fetch(`${faceApiBaseUrl()}/api/clinics/search`', self.script)
        self.assertIn("renderClinicResults(data)", self.script)
        self.assertIn("No listed dermatology practices were found", self.script)
        self.assertIn("clinic.osm_url", self.script)
        self.assertIn("https://www.google.com/maps/dir/", self.script)
        self.assertNotIn("https://www.google.com/maps/search/", self.script)
        self.assertNotIn("Your browser blocked the new tab.", self.script)

    def test_opening_the_clinics_page_requests_location_and_close_cancels_stale_results(self):
        self.assertIn('trigger.addEventListener("click", openClinicSearch)', self.script)
        self.assertIn("link.addEventListener(\"click\", openClinicSearch)", self.script)
        self.assertIn('document.body.dataset.page === "nearby-dermatologists"', self.script)
        self.assertIn("locationRequestSequence += 1", self.script)

    def test_viewer_uses_black_background_correct_camera_fit_and_keeps_real_layers(self):
        self.assertIn('new THREE.Color("#050709")', self.script)
        self.assertIn("const fillRatio = 0.72", self.script)
        self.assertIn("modelSize.y / (2 * Math.tan(verticalHalfFov))", self.script)
        self.assertIn("modelSize.x / (2 * Math.tan(horizontalHalfFov))", self.script)
        self.assertIn("display.photoTexture", self.script)
        self.assertIn("display.wireframe", self.script)
        self.assertIn("display.acneOverlay", self.script)
        self.assertIn("faceViewer.camera.near = Math.max", self.script)

    def test_uv_feature_overlay_uses_a_projected_skin_mask_not_nonzero_bleed(self):
        main = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('"eligible_skin": mask.astype(np.float32) / 255.0', main)
        self.assertIn("projected_skin_mask >= 128", main)
        self.assertIn("skin_mask=uv_skin_mask", main)
        self.assertNotIn("skin_mask=uv_array > 0", main)

    def test_responsive_face_toolbar_reserves_canvas_space(self):
        styles = (PROJECT_ROOT / "analysis-workspace.css").read_text(encoding="utf-8")
        self.assertIn(".clinic-search-toolbar", styles)
        frame_rule = styles.rindex(
            ".immersive-viewer .face-viewer-frame {\n  position: relative;"
        )
        frame_styles = styles[frame_rule : styles.index("}", frame_rule)]
        self.assertIn("position: relative", frame_styles)
        self.assertIn("flex: 1 1 auto", frame_styles)
        self.assertIn("margin: 5px 5px 29px", styles)
        self.assertIn(
            ".immersive-viewer .face-view-controls:nth-of-type(2) {\n  top: auto;\n  margin: 8px 20px 0;",
            styles,
        )
        mobile_row = styles.rindex(".immersive-viewer .face-view-controls:nth-of-type(2)")
        mobile_row_styles = styles[mobile_row : styles.index("}", mobile_row)]
        self.assertIn("top: auto", mobile_row_styles)


if __name__ == "__main__":
    unittest.main()