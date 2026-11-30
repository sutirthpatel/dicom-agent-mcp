"""De-identification based on the DICOM PS3.15 Basic Application Confidentiality Profile (subset).

Options applied: Retain Patient Characteristics, and (by default) Retain Longitudinal Temporal
Information with Modified Dates. Pixel data is not inspected or altered: burned-in text is flagged,
not removed. This is a research aid, not a validated de-identification product.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import secrets
from pathlib import Path
from typing import Any, Literal

from pydicom import Dataset
from pydicom.dataelem import DataElement
from pydicom.sequence import Sequence
from pydicom.uid import UID

from .datasets import check_uid
from .imaging import read_dataset

DateMode = Literal["shift", "keep"]

# Attributes deleted outright (identifying, or free text that often contains identifiers).
REMOVE = [
    "OtherPatientIDs", "OtherPatientIDsSequence", "OtherPatientNames", "PatientBirthName", "PatientBirthTime",
    "PatientMotherBirthName", "PatientAddress", "PatientTelephoneNumbers", "PatientTelecomInformation",
    "CountryOfResidence", "RegionOfResidence", "MilitaryRank", "BranchOfService", "MedicalRecordLocator",
    "Occupation", "EthnicGroup", "PatientReligiousPreference", "AdditionalPatientHistory", "PatientComments",
    "IssuerOfPatientID", "IssuerOfPatientIDQualifiersSequence", "PatientInsurancePlanCodeSequence",
    "InsurancePlanIdentification", "ResponsiblePerson", "ResponsibleOrganization", "MedicalAlerts", "Allergies",
    "PerformingPhysicianName", "NameOfPhysiciansReadingStudy", "OperatorsName", "PhysiciansOfRecord",
    "RequestingPhysician", "ScheduledPerformingPhysicianName", "ContentCreatorName", "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers", "ReferringPhysicianIdentificationSequence",
    "ConsultingPhysicianName", "PhysiciansOfRecordIdentificationSequence",
    "PerformingPhysicianIdentificationSequence", "OperatorIdentificationSequence",
    "RequestingPhysicianIdentificationSequence", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "InstitutionCodeSequence", "StationName", "DeviceSerialNumber",
    "DetectorID", "CassetteID", "GantryID", "PlateID", "ScheduledStationAETitle", "ScheduledStationName",
    "PerformedStationAETitle", "PerformedStationName", "RequestAttributesSequence", "ReferencedPatientSequence",
    "CurrentPatientLocation", "PatientInstitutionResidence", "AdmissionID", "IssuerOfAdmissionID",
    "ServiceEpisodeID", "IssuerOfServiceEpisodeID", "ServiceEpisodeDescription", "ImageComments",
    "RequestedProcedureDescription", "PerformedProcedureStepDescription", "PerformedProcedureStepID",
    "ScheduledProcedureStepDescription", "AdmittingDiagnosesDescription", "DerivationDescription", "TextComments",
    "VisitComments", "InterpretationText", "StudyComments", "ResultsComments",
    "FillerOrderNumberImagingServiceRequest", "PlacerOrderNumberImagingServiceRequest", "RequestingService",
    "OrderCallbackPhoneNumber", "VerifyingObserverName", "VerifyingObserverIdentificationCodeSequence",
    "HumanPerformerName", "ReviewerName", "NamesOfIntendedRecipientsOfResults",
    "DistributionName", "DistributionAddress", "PersonAddress", "PersonTelephoneNumbers",
    "ConfidentialityConstraintOnPatientDataDescription", "SpecialNeeds", "PatientState",
]
# Type 2 attributes kept but emptied.
EMPTY = ["PatientBirthDate", "ReferringPhysicianName", "AccessionNumber", "StudyID"]
# Descriptions that can contain identifiers; emptied unless keep_descriptions is set.
DESCRIPTIONS = ["StudyDescription", "SeriesDescription", "ProtocolName"]
# Content that may carry identifiers inside the pixels.
PIXEL_RISK_MODALITIES = {"US", "SC", "OT", "XC", "ES", "DOC", "SM"}


class Deidentifier:
    def __init__(self, key: bytes | None, date_mode: DateMode = "shift", keep_descriptions: bool = False, keep_private: bool = False):
        # Without a configured key, pseudonyms are random per call and cannot be linked across calls.
        self.linkable = key is not None
        self.key = key or secrets.token_bytes(32)
        self.date_mode = date_mode
        self.keep_descriptions = keep_descriptions
        self.keep_private = keep_private

    def _digest(self, *parts: str) -> str:
        return hmac.new(self.key, "|".join(parts).encode(), hashlib.sha256).hexdigest()

    def uid(self, value: str) -> str:
        # generate_uid(prefix=None) ignores entropy_srcs, so derive the 2.25 UUID-style UID from the HMAC directly.
        return f"2.25.{int(self._digest('uid', value)[:32], 16)}"

    def date_offset(self, patient_id: str) -> dt.timedelta:
        return dt.timedelta(days=-(1 + int(self._digest("date", patient_id), 16) % 730))

    def apply(self, ds: Dataset) -> tuple[list[str], dict[str, int]]:
        """De-identify in place. Returns residual-risk warnings and per-file audit counts."""
        warnings: list[str] = []
        audit = {
            "removed": 0,
            "emptied": 0,
            "overlays_curves_removed": 0,
            "private_tags_removed": 0,
            "private_tags_kept": 0,
            "uids_remapped": 0,
            "dates_shifted": 0,
            "pixel_risk": 0,
        }
        patient_id = str(ds.get("PatientID", ""))
        pseudonym = self._digest("patient", patient_id)[:10].upper()
        offset = self.date_offset(patient_id)

        if ds.get("BurnedInAnnotation") == "YES":
            warnings.append("BurnedInAnnotation is YES: the pixels contain text that was not removed.")
            audit["pixel_risk"] = 1
        elif ds.get("Modality") in PIXEL_RISK_MODALITIES or "Secondary Capture" in UID(str(ds.get("SOPClassUID", ""))).name:
            warnings.append(f"{ds.get('Modality')} images often carry burned-in identifiers; review the pixels.")
            audit["pixel_risk"] = 1

        private_tags = [t for t in ds.keys() if t.is_private]
        if self.keep_private:
            audit["private_tags_kept"] = len(private_tags)
        else:
            audit["private_tags_removed"] = len(private_tags)
            ds.remove_private_tags()

        for keyword in REMOVE:
            if keyword in ds:
                delattr(ds, keyword)
                audit["removed"] += 1
        for keyword in EMPTY + ([] if self.keep_descriptions else DESCRIPTIONS):
            if keyword in ds and ds[keyword].value not in (None, ""):
                ds[keyword].value = ""
                audit["emptied"] += 1

        overlay_tags = [t for t in ds.keys() if t.group & 0xFF00 in (0x5000, 0x6000) and t.group % 2 == 0]
        for tag in overlay_tags:
            del ds[tag]  # curves and overlays can hold annotations
        audit["overlays_curves_removed"] = len(overlay_tags)

        def visit(dataset: Dataset, elem: DataElement) -> None:
            if elem.VR == "UI" and elem.value:
                before = elem.value
                elem.value = self._map_uids(elem.value)
                if elem.value != before:
                    audit["uids_remapped"] += 1
            elif elem.VR == "PN" and elem.keyword != "PatientName" and elem.value not in (None, ""):
                elem.value = ""
                audit["emptied"] += 1
            elif elem.VR in ("DA", "DT") and elem.value and self.date_mode == "shift":
                shifted = _shift(elem.value, elem.VR, offset)
                if shifted != elem.value:
                    audit["dates_shifted"] += 1
                elem.value = shifted

        ds.walk(visit)
        ds.PatientName = f"ANON^{pseudonym}"
        ds.PatientID = f"ANON{pseudonym}"
        ds.PatientIdentityRemoved = "YES"
        ds.LongitudinalTemporalInformationModified = "MODIFIED" if self.date_mode == "shift" else "UNMODIFIED"
        codes = [("113100", "Basic Application Confidentiality Profile"), ("113108", "Retain Patient Characteristics Option")]
        if self.date_mode == "shift":
            codes.append(("113107", "Retain Longitudinal Temporal Information Modified Dates Option"))
        else:
            codes.append(("113106", "Retain Longitudinal Temporal Information Full Dates Option"))
        if self.keep_descriptions:
            warnings.append("Study/series descriptions and protocol names were kept unreviewed.")
        if self.keep_private:
            warnings.append("Private tags were kept; they may contain identifiers.")
            codes.append(("113111", "Retain Safe Private Option"))
        ds.DeidentificationMethod = "dicom-agent-mcp basic profile"
        ds.DeidentificationMethodCodeSequence = Sequence([_code(v, m) for v, m in codes])
        if "SOPInstanceUID" in ds and hasattr(ds, "file_meta"):
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        return warnings, audit

    def _map_uids(self, value: Any) -> Any:
        if isinstance(value, (list, tuple)) or (hasattr(value, "__iter__") and not isinstance(value, str)):
            return [self._map_one(v) for v in value]
        return self._map_one(value)

    def _map_one(self, value: str) -> str:
        uid = UID(str(value))
        # Registered UIDs (SOP classes, transfer syntaxes, coding schemes) identify standards, not people.
        return str(uid) if uid.name != str(uid) else self.uid(str(uid))


def _code(value: str, meaning: str) -> Dataset:
    item = Dataset()
    item.CodeValue = value
    item.CodingSchemeDesignator = "DCM"
    item.CodeMeaning = meaning
    return item


def _shift(value: Any, vr: str, offset: dt.timedelta) -> Any:
    if not isinstance(value, str) and hasattr(value, "__iter__"):
        return [_shift(v, vr, offset) for v in value]
    text = str(value)
    try:
        shifted = (dt.datetime.strptime(text[:8], "%Y%m%d") + offset).strftime("%Y%m%d")
    except ValueError:
        return ""  # unparseable dates are dropped rather than kept
    return shifted if vr == "DA" else shifted + text[8:]


def _short(uid: Any) -> str:
    return hashlib.sha256(check_uid(str(uid)).encode()).hexdigest()[:16]


def deidentify_files(files: list[Path], output_root: Path, deidentifier: Deidentifier) -> dict[str, Any]:
    outputs: list[dict[str, str]] = []
    warnings: set[str] = set()
    audit: dict[str, Any] = {
        "removed_elements": 0,
        "emptied_elements": 0,
        "overlays_curves_removed": 0,
        "private_tags_removed": 0,
        "private_tags_kept": 0,
        "uids_remapped": 0,
        "dates_shifted": 0,
        "pixel_risk_files": 0,
    }
    for path in files:
        ds = read_dataset(path)
        file_warnings, file_audit = deidentifier.apply(ds)
        warnings.update(file_warnings)
        audit["removed_elements"] += file_audit["removed"]
        audit["emptied_elements"] += file_audit["emptied"]
        audit["overlays_curves_removed"] += file_audit["overlays_curves_removed"]
        audit["private_tags_removed"] += file_audit["private_tags_removed"]
        audit["private_tags_kept"] += file_audit["private_tags_kept"]
        audit["uids_remapped"] += file_audit["uids_remapped"]
        audit["dates_shifted"] += file_audit["dates_shifted"]
        audit["pixel_risk_files"] += file_audit["pixel_risk"]
        # Short digests keep paths under Windows MAX_PATH; the full UIDs stay inside the files.
        target = output_root / _short(ds.StudyInstanceUID) / _short(ds.SeriesInstanceUID)
        target.mkdir(parents=True, exist_ok=True)
        out = target / f"{_short(ds.SOPInstanceUID)}.dcm"
        ds.save_as(out, enforce_file_format=True)
        outputs.append({
            "source": str(path), "output": str(out),
            "study_uid": str(ds.StudyInstanceUID), "series_uid": str(ds.SeriesInstanceUID), "sop_instance_uid": str(ds.SOPInstanceUID),
        })
    return {
        "count": len(outputs), "output_dir": str(output_root), "files": outputs,
        "linkable": deidentifier.linkable, "date_mode": deidentifier.date_mode,
        "warnings": sorted(warnings),
        "audit": audit,
        "note": "Basic-profile subset; pixel data is not scrubbed. Review before sharing outside your organization.",
    }
