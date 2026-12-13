from __future__ import annotations

from aws_cdk import Tags
from constructs import Construct

# A tag change on these types is not an in-place update: on an SSM parameter it re-puts the secret placeholder
# over the live value, and on a Cost Explorer monitor or subscription (ResourceTags: replacement) it re-creates a
# resource whose fixed name already exists, which failed and rolled back the foundation on 2026-12-14.
UNTAGGABLE_IN_PLACE = ["AWS::SSM::Parameter", "AWS::CE::AnomalyMonitor", "AWS::CE::AnomalySubscription"]


def tag_managed_by_cdk(scope: Construct) -> None:
    Tags.of(scope).add("ManagedBy", "CDK", exclude_resource_types=UNTAGGABLE_IN_PLACE)
